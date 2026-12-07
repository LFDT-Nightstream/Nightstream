import ProtogaLattice.Proofs.Folding.SlackFold.Tree

/-! # The DR-001 fold and its witness extractor -/

namespace ProtogaLattice.Claims.Fold

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols
open scoped Matrix

variable {R : Type*} [CommRing R]

variable {κ m k : ℕ}

/-- DR-001. The honest fold of a valid homogenized accumulator and valid fresh inputs
preserves the homogenized relation with output norm bound γ + kTB. -/
theorem repaired_complete {κ m mRP n t k d γ B : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k}
    {ws : Fin (k + 1) → Fin m → R} (hacc : HAccRel N A f d γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, FoldRel N A f B 1 (inp.fresh j) ⟨ws j.succ, 1⟩) (δ α : R) :
    hfoldChecks d ((hfoldHonest d f inp ws).G δ α) ∧
      ∀ c : Fin k → R, (∀ j, c j ∈ Ch.C) →
        HAccRel N A f d (γ + k * Ch.T * B) 1
          (hfoldVerifier inp δ α ((hfoldHonest d f inp ws).F δ) ((hfoldHonest d f inp ws).G δ α) c)
          ((hfoldHonest d f inp ws).out δ α c) :=
  hfold_complete Ch hdeg hacc hfresh δ α

variable {mRP n t : ℕ}

/-- DR-001. Given an accepting challenge tree of the stated widths and two coordinate-wise
distinct leaves at one node, extraction gives relaxed input witnesses when all collisions vanish.
Each nonzero collision solves the stated Module-SIS instance. -/
theorem repaired_extract {d γ : ℕ} {N : NormModel R} (Ch : ChallengeSet N) (hd : 1 ≤ d)
    (hn : n ≤ 2 ^ t) {Sδ : Finset R} {Sα : R → Finset R} {Sc : R → R → Finset R}
    (hSδ : Sδ ⊆ Ch.C) (hδ : n ≤ Sδ.card)
    (hSα : ∀ δ ∈ Sδ, Sα δ ⊆ Ch.C ∧ t < (Sα δ).card)
    (hSc : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, Sc δ α ⊆ Ch.C ∧ d < (Sc δ α).card)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k} {P : HFoldProver R m t k}
    (hacc : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c : Fin k → R, (∀ j, c j ∈ Sc δ α) →
      HFoldAccepts N A f d γ inp P δ α c)
    {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ Sδ) (hα₀ : α₀ ∈ Sα δ₀) {c c' : Fin k → R}
    (hc : ∀ j, c j ∈ Sc δ₀ α₀) (hc' : ∀ j, c' j ∈ Sc δ₀ α₀) (hne : ∀ j, c j ≠ c' j) :
    (∀ j, IsUnit (c j - c' j)) ∧ IsUnit (rewindSlack c c') ∧
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
        hfoldCollision P δ₀ α₀ c c' δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (hfoldCollision P δ₀ α₀ c c' δ α c'')) ∧
      ((∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
          hfoldCollision P δ₀ α₀ c c' δ α c'' = 0) →
        (∀ j, FoldRel N A f (2 * γ) (2 * Ch.T) (inp.fresh j)
            ⟨hfoldExtract P δ₀ α₀ c c' j.succ, c j - c' j⟩) ∧
          HAccRel N A f d ((k + 1) * (2 * Ch.T) ^ k * γ) ((2 * Ch.T) ^ k) inp.acc
            ⟨hfoldExtract P δ₀ α₀ c c' 0, rewindSlack c c'⟩) :=
  hfold_extract_tree Ch hd hn hSδ hδ hSα hSc hdeg hacc hδ₀ hα₀ hc hc' hne

end ProtogaLattice.Claims.Fold
