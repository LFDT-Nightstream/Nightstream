import W24MediumNativeChecks
import W24MediumHeaderNativeReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Pieces.V2.Linked
open W24Link.PrefixLaw (K)
open Early.Transcript
open private Law.page_eq Law.page Law.freshPage from W24LinkedLawCells
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {raw other : ByteArray}

structure Visible (a : Body raw) (b : Body other) (d e : Draws) (i : Fin 75) : Prop where
  first : ∀ j : Fin 23, 2 + j.val ≤ i.val → (a.batch d 0).1 j = (b.batch e 0).1 j
  second : ∀ j : Fin 21, 28 + j.val ≤ i.val → (a.batch d 1).1 j = (b.batch e 1).1 j
  named : 49 ≤ i.val → a.named = b.named
  main : ∀ j : Fin 24, 51 + j.val ≤ i.val → (a.scalarBatch d).1 j = (b.scalarBatch e).1 j

private theorem recover {M : Type} [Nonempty M] {x y : M}
    (fits : ∀ v : M, Factored.CanPack M v)
    (eq : (cellFor x : Cell K 33 3029804899) = cellFor y) : x = y := by
  rw [← cellFor_message (fits x), ← cellFor_message (fits y), eq]

private theorem vector {n : ℕ} (h : n ≤ 33) {x y : Fin n → K}
    (eq : (cellFor x : Cell K 33 3029804899) = cellFor y) : x = y :=
  recover (fun v => (Page.sends («E» := K) (width := 33) (cap := 3029804899)
    (by decide)).vector _ v h) eq

private theorem full (x : Fin 9 → K) :
    WireRound.padded (⟨8, le_rfl, x, 0⟩ : WireRound K 8) = x := by
  funext j
  fin_cases j <;> rfl

theorem visible (a : Body raw) (b : Body other) (r r' : Pieces.V2.Registered) (d e : Draws) (i : Fin 75)
    (same : ∀ j ≤ i.val, (cellsOf (a.transcript r d).path j : Fin 4 → Cell K 33 3029804899) =
      cellsOf (b.transcript r' e).path j) : Visible a b d e i := by
  have cell (j : ℕ) (le : j ≤ i.val) :
      (cellsFrom (slots := 4) (Law.page a d ⟨j, by omega⟩) 0 0 : Cell K 33 3029804899) =
        cellsFrom (slots := 4) (Law.page b e ⟨j, by omega⟩) 0 0 := by
    have eq := congrFun (same j le) 0
    rw [Extract.cellsOf, Extract.cellsOf, Law.page_eq a r d ⟨j, by omega⟩, Law.page_eq b r' e ⟨j, by omega⟩] at eq
    exact eq
  constructor
  · intro j le
    have eq := cell _ le
    simp only [Law.page, dite_eq_left (show 2 ≤ 2 + j.val ∧ 2 + j.val < 25 by omega),
      Nat.add_sub_cancel_left, Law.freshPage, full] at eq
    exact vector (by decide) eq
  · intro j le
    have eq := cell _ le
    simp only [Law.page, dite_eq_right (show ¬(2 ≤ 28 + j.val ∧ 28 + j.val < 25) by omega),
      dite_eq_left (show 28 ≤ 28 + j.val ∧ 28 + j.val < 49 by omega),
      Nat.add_sub_cancel_left, Law.freshPage, full] at eq
    exact vector (by decide) eq
  · intro le
    exact recover named_fits (cell 49 le)
  · intro j le
    have eq := cell _ le
    simp only [Law.page, dite_eq_right (show ¬(2 ≤ 51 + j.val ∧ 51 + j.val < 25) by omega),
      dite_eq_right (show ¬(28 ≤ 51 + j.val ∧ 51 + j.val < 49) by omega),
      ite_eq_right (show 51 + j.val ≠ 49 by omega),
      dite_eq_left (show 51 ≤ 51 + j.val ∧ 51 + j.val < 75 by omega),
      Nat.add_sub_cancel_left] at eq
    exact vector (by decide) eq

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.visible
