import ProtogaLattice.Spec.Folding.Merged.FrontEnd

/-! # Acceptance and extraction for the merged step -/

namespace ProtogaLattice.Claims.CCS

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s κ t : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) [Fact q.Prime]

/-- Honest fresh and accumulator openings yield acceptance and exact claims on every challenge path. -/
theorem merged_complete {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hD : 1 ≤ D) (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    {γacc : ℕ} (hfresh : CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1)
    (hacc : PointAccRel bE pos N A (cs.priv P) γacc inst w0) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) :
    (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Accepts cr ctw idx bE b cs P x inst ρ ∧
      (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Exact bE pos cs P inst w0 w1 ρ :=
  merged_complete_of_rel cr ctw idx bE pos hN hb hD hDM A cs P x inst hfresh hacc ρ

/-- Assume the fresh commitment opens and every path of a tree with the stated branching bounds
accepts with exact evaluations. The ring opening has norm at most b − 1. Its decoding satisfies
the CCS after substitution of the public columns, and the accumulator equation holds. -/
theorem merged_sound {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hD : 1 ≤ D) (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    (hA : A *ᵥ w1 = cm1) {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    (h : ∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
      pr.Exact bE pos cs P inst w0 w1 ρ) :
    CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 ∧
      ∑ i : Fin ((s + 1) * ν),
        pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y w0 = inst.e :=
  merged_sound_tree_fresh cr ctw idx bE pos hN hb hD hDM A cs P x inst pr hA hα hβ hγ hr h

end ProtogaLattice.Claims.CCS
