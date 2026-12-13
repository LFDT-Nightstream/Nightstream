import W24PageModel
import tests.Meta.AxiomAudit

/-! Akita (36), specialized to 256 independent Shake256PagedV1 output pages.
An incomplete page causes setup failure, with no substituted coefficient. -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Pages
open NightstreamFPrime.Spec (fieldModulus F)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section
abbrev PageWords := Fin 4160 → Word
abbrev Output := Fin (2 ^ 20) → Zq

def slice (s : Output) (j : Fin 256) (i : Fin 4096) : Zq :=
  s ⟨j.val * 4096 + i.val, by omega⟩

theorem slice_vector (b : Blocks) (j : Fin 256) : slice (vector b) j = Setup.expand (b j) := by
  funext i
  simp only [slice, vector]
  have x : (⟨(j.val * 4096 + i.val) / 4096, by omega⟩ : Fin 256) = j := Fin.ext (by dsimp; omega)
  have y : (⟨(j.val * 4096 + i.val) % 4096, by omega⟩ : Fin 4096) = i := Fin.ext (by dsimp; omega)
  rw [x, y]

theorem vector_eq (s : Output) (b : Blocks)
    (pages : ∀ j, Setup.expand (b j) = slice s j) : vector b = s := by
  funext i
  unfold vector
  rw [pages]
  unfold slice
  exact congrArg s (Fin.ext (by dsimp; omega))

private def Fiber (t : Fin 4096 → Zq) :=
  {w : PageWords // ¬StreamFallback 4096 w ∧ Setup.expand w = t}

private def split (s : Output) :
    {b : Blocks // Good b ∧ vector b = s} ≃ ((j : Fin 256) → Fiber (slice s j)) where
  toFun b j := ⟨b.val j, b.property.1 j, (slice_vector b.val j).symm.trans
    (congrArg (fun t => slice t j) b.property.2)⟩
  invFun f := ⟨fun j => (f j).val, fun j => (f j).property.1, vector_eq s _ fun j => (f j).property.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

local instance (t : Fin 4096 → Zq) : Fintype (Fiber t) := by
  unfold Fiber
  infer_instance

private theorem count_page (t : Fin 4096 → Zq) :
    Fintype.card (Fiber t) = startCount wordCount 4160 4096 := by
  let e : (Fin 4096 → F) ≃ (Fin 4096 → Zq) :=
    Equiv.piCongrRight fun _ => (ZMod.finEquiv fieldModulus).toEquiv
  unfold Fiber
  rw [Fintype.card_subtype, ← card_streamElement (count := 4160) fieldModulus_le (e.symm t)]
  congr 1

theorem count (s : Output) :
    Fintype.card {b : Blocks // Good b ∧ vector b = s} = startCount wordCount 4160 4096 ^ 256 := by
  rw [Fintype.card_congr (split s), Fintype.card_pi]
  simp only [count_page, Finset.prod_const, Finset.card_univ, Fintype.card_fin]

theorem reaches (s : Output) : ∃ b, Good b ∧ vector b = s := by
  have positive := pow_pos (startCount_pos (bound := wordCount) (by decide) 4160 4096 (by decide)) 256
  rw [← count s] at positive
  exact nonempty_subtype.mp (Fintype.card_pos_iff.mp positive)

#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.count
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.reaches
end
end ProtogaLattice.Akita.Fresh24.Pages
