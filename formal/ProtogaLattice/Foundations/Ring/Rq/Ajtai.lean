import ProtogaLattice.Proofs.Transcript.Encoding.Spec
import Mathlib.Data.Matrix.Mul

/-!
# Ajtai commitments over the executable ring

Paper: Section 2.6 (Ajtai commitments) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`RqC.commit A w` is `Matrix.mulVec` over `RqC q N` (`commit_eq_mulVec`), and mapping it to `R_q`
gives the commitment `A w` of `Foundations.Commitments.Ajtai` for the images of `A` and `w`
(`toRq_commit`). A matrix travels as its entries row by row: `rowMajor A` has `κ n` entries,
entry `i n + j` is `A i j`, and `ofRowMajor` reads it back (`ofRowMajor_rowMajor`).
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math Matrix

theorem length_rowMajor {α : Type} {κ m : ℕ} (A : Fin κ → Fin m → α) :
    (rowMajor A).length = κ * m :=
  length_flatten_ofFn _ fun _ => List.length_ofFn

theorem getElem?_rowMajor {α : Type} {κ m : ℕ} (A : Fin κ → Fin m → α) (i : Fin κ) (j : Fin m) :
    (rowMajor A)[(i : ℕ) * m + j]? = some (A i j) := by
  rw [rowMajor, getElem?_flatten_ofFn _ (fun _ => List.length_ofFn) i j.isLt, List.getElem?_ofFn]
  simp

namespace RqC

variable {q N κ n : ℕ}

theorem ofRowMajor_rowMajor [NeZero q] (A : Fin κ → Fin n → RqC q N) :
    ofRowMajor κ n (rowMajor A) = A := by
  funext i j
  rw [ofRowMajor, List.getD_eq_getElem?_getD, getElem?_rowMajor, Option.getD_some]

variable [Fact (1 < q)] [NeZero N]

/-- The executable commitment is `A *ᵥ w` over the ring `RqC q N`. -/
theorem commit_eq_mulVec (A : Matrix (Fin κ) (Fin n) (RqC q N)) (w : Fin n → RqC q N) :
    commit A w = A *ᵥ w := by
  funext i
  unfold commit
  rw [sum_eq]
  rfl

/-- The executable commitment, mapped to `R_q`, is the commitment of the images. -/
theorem toRq_commit (A : Matrix (Fin κ) (Fin n) (RqC q N)) (w : Fin n → RqC q N) (i : Fin κ) :
    toRq (commit A w i) = (A.map toRq *ᵥ fun j => toRq (w j)) i := by
  rw [commit_eq_mulVec, ← equivRq_apply]
  exact RingHom.map_mulVec equivRq.toRingHom A w i

end RqC

end ProtogaLattice.Exec
