import W22SparseWork
import W22Levels
import W24SparseCouplingStage

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.W22.Native.Sparse

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.W24Link (Reply)
open Fresh24.W24Link.SparseCoupling (DrawSpec single)
open scoped BigOperators

noncomputable section

abbrev group₀ : FoldGroup :=
  ⟨(root.shape 0).blocks, (root.shape 0).innerDegree, root.carrierDegree 0, 31, 10, false⟩

abbrev group₁ : FoldGroup :=
  ⟨level₁.shape.blocks, level₁.shape.innerDegree, level₁.opening.carrierDegree, 31, 0, false⟩

abbrev group₂ : FoldGroup :=
  ⟨level₂.shape.blocks, level₂.shape.innerDegree, level₂.opening.carrierDegree, 31, 10, false⟩

abbrev filtered (S : Shape) : FoldGroup :=
  ⟨S.blocks, S.innerDegree, 64, 31, 11, true⟩

abbrev group₃ := filtered trace₃.shape
abbrev group₄ := filtered trace₄.shape
abbrev group₅ := filtered trace₅.shape
abbrev groupL := filtered terminal

abbrev count (_ : Fin 7) : ℕ := 1


def group (j : Fin 7) (_ : Fin (count j)) : FoldGroup :=
  ![group₀, group₁, group₂, group₃, group₄, group₅, groupL] j

theorem groups :
    Registered.layout.folds.map Fold.groups =
      [[group₀], [group₁], [group₂], [group₃], [group₄], [group₅]] ∧
    Registered.layout.terminal.group = groupL := ⟨rfl, rfl⟩

theorem widths :
    List.ofFn (fun j => Work.bits (start j)) = [7, 5, 5, 4, 3, 3, 3] ∧
    List.ofFn (fun j => (group j 0).coordinates) = [128, 38, 23, 11, 7, 7, 5] ∧
    List.ofFn (fun j => (group j 0).messageBytes) = [2048, 616, 368, 6600, 5608, 5608, 5112] := by
  decide +kernel

def draws : Fin 7 → DrawSpec :=
  ![single group₀ (fun b => index₀ ⟨0, b⟩) (CodeSlot.open Key20.open64 Key20.open64_fits),
    single group₁ index₁ (CodeSlot.open Key20.open128 Key20.open128_fits),
    single group₂ index₂ (CodeSlot.open Key20.open64 Key20.open64_fits),
    single group₃ index₃ CodeSlot.kept64,
    single group₄ index₄ CodeSlot.kept64,
    single group₅ index₅ CodeSlot.kept64,
    single groupL indexL CodeSlot.kept64]

abbrev BytesFor (j : Fin 7) := Bytes 8 × (draws j).Input

instance (j : Fin 7) : Fintype (draws j).Input := (draws j).finite
instance (j : Fin 7) : Nonempty (draws j).Input := (draws j).inhabited

def Reads {E : Type} [Fintype E] (j : Fin 7) (reply : Reply (CodeSlot E)) (u : BytesFor j) :=
  ∀ cs, worked (Bytes.array u.1) (Work.bits (start j)) = true →
    (draws j).sampled u.2 cs →
    reply none ∈ workZeros (CodeSlot E) (Work.bits (start j)) ∧ (draws j).decoded reply cs

variable (E : Type) [Fintype E] [Nonempty E]

theorem stage (j : Fin 7) :
    ∃ φ : Reply (CodeSlot E) × BytesFor j → BytesFor j,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card (Reply (CodeSlot E))) ∧
      ∀ reply u, Reads j reply (φ (reply, u)) := by
  have le := Work.bits_le (start j)
  fin_cases j
  · refine stage_fold_open _ _ Key20.open64_fits rfl (by decide) le (fun b => index₀ ⟨0, b⟩) ?_
    intro a b h
    exact eq_of_heq (Sigma.mk.inj (index₀.injective h)).2
  · exact stage_fold_open _ _ Key20.open128_fits rfl (by decide) le _ index₁.injective
  · exact stage_fold_open _ _ Key20.open64_fits rfl (by decide) le _ index₂.injective
  · exact stage_fold_kept64 _ _ le _ index₃.injective
  · exact stage_fold_kept64 _ _ le _ index₄.injective
  · exact stage_fold_kept64 _ _ le _ index₅.injective
  · exact stage_fold_kept64 _ _ le _ indexL.injective

def emit (j : Fin 7) := (stage E j).choose

theorem fibres (j : Fin 7) (y : BytesFor j) :
    Nat.card {x // emit E j x = y} = Fintype.card (Reply (CodeSlot E)) :=
  (stage E j).choose_spec.1 y

theorem reads (j : Fin 7) (reply : Reply (CodeSlot E)) (u : BytesFor j) :
    Reads j reply (emit E j (reply, u)) :=
  (stage E j).choose_spec.2 reply u

theorem uniform (j : Fin 7) (F : BytesFor j → ℝ) :
    (𝔼 x, F (emit E j x)) = 𝔼 y, F y := expect_fibres _ (fibres E j) F

theorem uniformAll (F : ((j : Fin 7) → BytesFor j) → ℝ) :
    (𝔼 x : (j : Fin 7) → Reply (CodeSlot E) × BytesFor j, F (fun j => emit E j (x j))) = 𝔼 y, F y :=
  expect_coupled (emit E) (fibres E) F

end
end ProtogaLattice.Akita.W22.Native.Sparse

#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.groups
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.widths
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.stage
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.fibres
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.reads
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.uniform
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.uniformAll
