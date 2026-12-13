import W24WorkLawProduct
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageCoupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
noncomputable section
open scoped BigOperators

abbrev group₀ (g : Fin 1) : FoldGroup :=
  ⟨(root.shape g).blocks, (root.shape g).innerDegree, 128, 31, 0, false⟩

abbrev group₁ (g : Fin 2) : FoldGroup :=
  ⟨(offload.shape g).blocks, (offload.shape g).innerDegree, 128, 31, 0, false⟩

abbrev group₂ : FoldGroup :=
  ⟨packing.shape.blocks, packing.shape.innerDegree, 64, 31, 10, false⟩

abbrev group₃ : FoldGroup :=
  ⟨trace₃.shape.blocks, trace₃.shape.innerDegree, 128, 31, 0, true⟩

abbrev group₄ : FoldGroup :=
  ⟨trace₄.shape.blocks, trace₄.shape.innerDegree, 128, 31, 0, false⟩

abbrev group₅ : FoldGroup :=
  ⟨trace₅.shape.blocks, trace₅.shape.innerDegree, 64, 31, 11, true⟩

abbrev groupL : FoldGroup :=
  ⟨terminal.blocks, terminal.innerDegree, 64, 31, 11, true⟩

theorem groups (zMax rice : ℕ) :
    (layout24 zMax rice).folds.map Fold.groups =
      [List.ofFn group₀, List.ofFn group₁, [group₂], [group₃], [group₄], [group₅]] ∧
    (layout24 zMax rice).terminal.group = groupL := ⟨rfl, rfl⟩

theorem widths :
    List.ofFn Work.start = [75, 150, 223, 310, 395, 473, 567] ∧
    List.ofFn (fun j => Work.bits (Work.start j)) = [6, 6, 5, 4, 3, 3, 3] ∧
    [group₀ 0, group₁ 0, group₁ 1, group₂, group₃, group₄, group₅, groupL].map
      FoldGroup.coordinates = [128, 32, 39, 26, 13, 11, 5, 6] ∧
    [group₀ 0, group₁ 0, group₁ 1, group₂, group₃, group₄, group₅, groupL].map
      FoldGroup.messageBytes = [2064, 520, 632, 416, 3368, 184, 5112, 5360] := by
  decide +kernel

variable (E : Type) [Fintype E] [Nonempty E]

theorem stage₀ : FoldsCoupling E group₀ (Work.bits 75)
    (fun g b => index₀ ⟨g, b⟩) (fun _ => CodeSlot.open Key20.open128 Key20.open128_fits) :=
  stage_folds_open (fun g : Fin 1 => (root.shape g).blocks) (fun g => (root.shape g).innerDegree)
    (fun _ => Key20.open128) (fun _ => Key20.open128_fits) (fun _ => rfl) (fun _ => by decide)
    (by decide +kernel) _ index₀.injective

theorem stage₁ : FoldsCoupling E group₁ (Work.bits 150)
    (fun g b => index₁ ⟨g, b⟩) (fun _ => CodeSlot.open Key20.open128 Key20.open128_fits) :=
  stage_folds_open (fun g : Fin 2 => (offload.shape g).blocks) (fun g => (offload.shape g).innerDegree)
    (fun _ => Key20.open128) (fun _ => Key20.open128_fits) (fun _ => rfl) (fun _ => by decide)
    (by decide +kernel) _ index₁.injective

theorem stage₂ : FoldCoupling E group₂ (Work.bits 223) index₂
    (CodeSlot.open Key20.open64 Key20.open64_fits) :=
  stage_fold_open _ _ Key20.open64_fits rfl (by decide) (by decide +kernel) _ index₂.injective

theorem stage₃ : FoldCoupling E group₃ (Work.bits 310) index₃ CodeSlot.kept128 :=
  stage_fold_kept128 _ _ (by decide +kernel) _ index₃.injective

theorem stage₄ : FoldCoupling E group₄ (Work.bits 395) index₄
    (CodeSlot.open Key20.open128 Key20.open128_fits) :=
  stage_fold_open _ _ Key20.open128_fits rfl (by decide) (by decide +kernel) _ index₄.injective

theorem stage₅ : FoldCoupling E group₅ (Work.bits 473) index₅ CodeSlot.kept64 :=
  stage_fold_kept64 _ _ (by decide +kernel) _ index₅.injective

theorem stageL : FoldCoupling E groupL (Work.bits 567) indexL CodeSlot.kept64 :=
  stage_fold_kept64 _ _ (by decide +kernel) _ indexL.injective

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.widths
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.groups
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage₁
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stage₅
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.stageL

end
end ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling
