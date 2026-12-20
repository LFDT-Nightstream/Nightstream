import W22NativeReads
import W22NativeMoves

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

open Fresh24.W24Link.FieldReadout (arities leafAt binaryAt batchAt pointKey)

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

abbrev LevelSites (k : ℕ) (l : Fin 6) := FoldSites k (fusedIndex (layout22 0 0) l) l (fold22 l)

theorem sites₀ : LevelSites 72 0 := by decide +kernel
theorem sites₁ : LevelSites 124 1 := by decide +kernel
theorem sites₂ : LevelSites 172 2 := by decide +kernel
theorem sites₃ : LevelSites 238 3 := by decide +kernel
theorem sites₄ : LevelSites 319 4 := by decide +kernel
theorem sites₅ : LevelSites 413 5 := by decide +kernel

def tailAt : Option TraceStage → ℕ
  | some st => fusedIndex (layout22 0 0) st.level
  | none => 1397

def TailSites (k c l n : ℕ) : Prop :=
  Single k c ⟨l+1, "tensor.eta", none⟩ 1 ∧
  Sequence (k+1) (pointKey ⟨l+1, "tensor.sumcheck", none⟩) c n ∧
  roundsAt ((skeleton (layout22 0 0)).zipIdx.take c) ⟨l+1, "tensor.sumcheck", none⟩ n 2 = true

instance (k c l n : ℕ) : Decidable (TailSites k c l n) := by unfold TailSites; infer_instance

abbrev TensorSites (k : ℕ) (a : Option TraceStage) :=
  TailSites k (tailAt a) (previousLevel a) ((fold22 (previousLevel a)).vars - 1)

theorem tail₂ : TensorSites 217 (some .third) := by decide +kernel
theorem tail₃ : TensorSites 300 (some .fourth) := by decide +kernel
theorem tail₄ : TensorSites 395 (some .fifth) := by decide +kernel
theorem tail₅ : TensorSites 489 none := by decide +kernel

#audit_axioms ProtogaLattice.Akita.W22.Native.sites₀
#audit_axioms ProtogaLattice.Akita.W22.Native.sites₁
#audit_axioms ProtogaLattice.Akita.W22.Native.sites₂
#audit_axioms ProtogaLattice.Akita.W22.Native.sites₃
#audit_axioms ProtogaLattice.Akita.W22.Native.sites₄
#audit_axioms ProtogaLattice.Akita.W22.Native.sites₅
#audit_axioms ProtogaLattice.Akita.W22.Native.tail₂
#audit_axioms ProtogaLattice.Akita.W22.Native.tail₃
#audit_axioms ProtogaLattice.Akita.W22.Native.tail₄
#audit_axioms ProtogaLattice.Akita.W22.Native.tail₅

end
end ProtogaLattice.Akita.W22.Native
