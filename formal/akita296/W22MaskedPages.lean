import W22MaskedAddress
import W22VisibleDigest

/-! # W22 terminal masking on the public wire before the response -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.W24Terminal (Last)
open Native
open Exec
open private Native.Stage.release from W22StagePages

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => BodyCodec.E
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := Fresh24.challengeDegreeTwo

noncomputable section

variable {r : Early.Registered} {w : Wire r} {src : Stage.Source K} {k : ℕ}

theorem pages_before (x y : Stage.Source K) (hi : k < 71) : Stage.pages x k = Stage.pages y k := by
  apply Stage.causal
  constructor <;> intro h <;> omega

theorem eOf_pages (data : w.2.data = Stage.pages src k) (le : 506 ≤ k) :
    eOf w = src.hidden.e := by
  rw [eOf, data]
  exact Stage.pages_e src le

theorem tOf_pages (data : w.2.data = Stage.pages src k) (le : 413 ≤ k) :
    tOf w = fun i : Fin terminal.innerRank => src.hidden.t i := by
  rw [tOf, data]
  exact Stage.pages_t src le

private theorem mask_release {A : Type} [Zero A] {n : ℕ}
    {a b : Fin terminal.blocks → A}
    (same : ∀ i : Fin terminal.blocks, i.val < terminal.blocks - 1 → a i = b i) :
    (if n ≤ k then
        Function.update (Native.Stage.release k n (0 : Fin terminal.blocks → A) a) last 0
      else Native.Stage.release k n 0 a) =
      (if n ≤ k then
        Function.update (Native.Stage.release k n (0 : Fin terminal.blocks → A) b) last 0
      else Native.Stage.release k n 0 b) := by
  unfold Native.Stage.release
  split
  · funext i
    by_cases eq : i = last
    · rw [eq, Function.update_self, Function.update_self]
    · rw [Function.update_of_ne eq, Function.update_of_ne eq]
      have ne : i.val ≠ terminal.blocks - 1 := fun h => eq (Fin.ext h)
      exact same i (by omega)
  · rfl

theorem erase_pages (w : Wire r) (src : Stage.Source K) (h : Last) (hi : k < 507) :
    erase k (w.1, {w.2 with data := Stage.pages src k}) =
      erase k (w.1, {w.2 with data := Stage.pages {src with hidden := h, z := #[]} k}) := by
  simp only [erase, write, Stage.pages, Prod.mk.injEq, Public.Slot.mk.injEq, Data.mk.injEq,
    eq_self, true_and, and_true]
  refine ⟨mask_release ?_, mask_release ?_, ?_⟩
  · intro i bound
    funext j
    unfold stateOf
    erw [ite_eq_left bound, ite_eq_left bound]
  · intro i bound
    unfold partialsOf
    erw [ite_eq_left bound, ite_eq_left bound]
  · simp only [Native.Stage.release, ite_eq_right (Nat.not_le.mpr hi)]

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.pages_before
#audit_axioms ProtogaLattice.Akita.W22.Short.eOf_pages
#audit_axioms ProtogaLattice.Akita.W22.Short.tOf_pages
#audit_axioms ProtogaLattice.Akita.W22.Short.erase_pages
