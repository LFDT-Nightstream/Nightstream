import ProtogaLattice.Proofs.Folding.PGLFold.Extract

/-! # The Figure 2 fold and its opening extractor -/

namespace ProtogaLattice.Claims.Fold

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols
open scoped Matrix

variable {R : Type*} [CommRing R]

/-- Figure 2 with ERR-PGL-001 and ERR-PGL-002. Honest inputs and constraints vanishing at zero
give an output accumulator of norm at most γ + (2kT + 1)B. -/
theorem complete {κ m mRP n t k d γ B : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hf0 : ∀ i, eval 0 (f i) = 0)
    {inp : FoldInput R κ mRP t k} {ws : Fin (k + 1) → Fin m → R}
    (hacc : AccRel N A f γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, FoldRel N A f B 1 (inp.fresh j) ⟨ws j.succ, 1⟩) (δ α : R) {y : Fin k → R}
    (hy : ∀ j, y j ∈ Ch.C) :
    (∀ r s, r ≤ s → ((foldHonest f inp ws).K δ α r s).totalDegree ≤ d - 2) ∧
      AccRel N A f (γ + (2 * k * Ch.T + 1) * B) 1
        (foldVerifier inp δ α ((foldHonest f inp ws).F δ) ((foldHonest f inp ws).K δ α) y)
        ((foldHonest f inp ws).out δ α y) :=
  fold_complete Ch hdeg hf0 hacc hfresh δ α hy

variable {κ m k : ℕ}

/-- Given bounded affine openings throughout a challenge grid, coordinate-wise distinct rewinds
recover input commitment openings and give an explicit Module-SIS bound for nonzero collisions. -/
theorem extract_openings {γ : ℕ} {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R}
    (hSC : S ⊆ Ch.C) {A : Matrix (Fin κ) (Fin m) R} {cms : Fin (k + 1) → Fin κ → R}
    {w : R → R → (Fin k → R) → Fin m → R}
    (hacc : ∀ δ ∈ S, ∀ α ∈ S, ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      IsAffOpening N A γ (topDiff cms) y (w δ α y))
    {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S) {y y' : Fin k → R} (hy : ∀ j, y j ∈ S)
    (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j) :
    IsUnit (rewindSlack y y') ∧ (∀ j, IsUnit (foldSlack y y' j)) ∧
      (∀ j, A *ᵥ foldExtract w δ₀ α₀ y y' j = cms j) ∧
      (∀ j : Fin k, N.opNorm (foldSlack y y' j) ≤ (2 * Ch.T) ^ (k - j) ∧
        N.vecNorm (foldSlack y y' j • foldExtract w δ₀ α₀ y y' j.succ) ≤
          (k - j) * (2 * Ch.T) ^ (k - j - 1) * (2 * γ)) ∧
      N.opNorm (rewindSlack y y') ≤ (2 * Ch.T) ^ k ∧
      N.vecNorm (rewindSlack y y' • foldExtract w δ₀ α₀ y y' 0) ≤
        (2 * Ch.T) ^ k * γ + k * (Ch.T + 1) * (2 * Ch.T) ^ (k - 1) * (2 * γ) ∧
      (∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        foldCollision w δ₀ α₀ y y' δ α y'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (foldCollision w δ₀ α₀ y y' δ α y'')) ∧
      ((∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
          foldCollision w δ₀ α₀ y y' δ α y'' = 0) →
        ∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
          w δ α y'' = fig2Comb (fig2Point y'') (foldExtract w δ₀ α₀ y y')) :=
  fold_extract Ch hSC hacc hδ₀ hα₀ hy hy' hne

end ProtogaLattice.Claims.Fold
