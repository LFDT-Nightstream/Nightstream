import W24ReadMovesFold

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable section

def ProductSites (c l n : ℕ) : ℕ → List (ℕ × ℕ) → Prop
  | _, [] => True
  | k, p :: ps =>
    Sequence k (pointKey ⟨l, s!"range.{p.2}", none⟩) c n ∧
    Single (k+n) c ⟨l, s!"range.{p.2}.batch", none⟩ 1 ∧
    ProductSites c l n (k+n+1) ps

instance prodDec (c l n : ℕ) : (k : ℕ) → (ps : List (ℕ × ℕ)) → Decidable (ProductSites c l n k ps)
  | _, [] => isTrue trivial
  | k, _ :: ps => by
    rw [ProductSites]
    letI := prodDec c l n (k+n+1) ps
    infer_instance

def FoldSites (k c l : ℕ) (F : Fold) : Prop :=
  Single k c ⟨l, "alpha", none⟩ 1 ∧
  Single (k+1) c ⟨l, "tau0", none⟩ F.vars ∧ F.vars ≠ 1 ∧
  Single (k+2) c ⟨l, "tau1", none⟩ F.batch ∧ F.batch ≠ 1 ∧
  ProductSites c l F.vars (k+3) (arities F).zipIdx ∧
  (F.euclidean = false → Sequence (leafAt k F) (pointKey ⟨l, "range.leaf", none⟩) c F.vars) ∧
  (F.euclidean = true →
    Single (leafAt k F) c ⟨l, "norm.merge", none⟩ 1 ∧
    Sequence (leafAt k F+1) (pointKey ⟨l, "norm.sumcheck", none⟩) c F.vars ∧
    Single (leafAt k F+1+F.vars) c ⟨l, "norm.virtual_batch", none⟩ 1) ∧
  (F.compressed = true → Single (binaryAt k F) c ⟨l, "binary_batch", none⟩ 1) ∧
  Single (batchAt k F) c ⟨l, "stage2_batch", none⟩ 1 ∧
  Sequence (batchAt k F+1) (pointKey ⟨l, "fused", none⟩) c F.vars

instance (k c l : ℕ) (F : Fold) : Decidable (FoldSites k c l F) := by
  unfold FoldSites
  infer_instance

abbrev LevelSites (k : ℕ) (l : Fin 6) := FoldSites k (fusedIndex (layout24 0 0) l) l (fold24 l)

theorem sites₀ : LevelSites 76 0 := by decide +kernel
theorem sites₁ : LevelSites 151 1 := by decide +kernel
theorem sites₂ : LevelSites 224 2 := by decide +kernel
theorem sites₃ : LevelSites 311 3 := by decide +kernel
theorem sites₄ : LevelSites 396 4 := by decide +kernel
theorem sites₅ : LevelSites 474 5 := by decide +kernel

theorem setupSites : Sequence (endAt 76 (fold24 0)) (pointKey ⟨0, "stage3", none⟩)
    (fusedIndex (layout24 0 0) 0) 20 := by decide +kernel

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.sites₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.sites₁
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.sites₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.sites₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.sites₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.sites₅
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.setupSites

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
