import W24CellPathPresentation

/-! Akita §10.3. Each page carries the messages after the previous
draw, indexed within one of the seven checks. The weight draw at 149
has no intervening sum-check message on page 150. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24Link.Canonical

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

abbrev Cells (E : Type) := Fin 4 → Cell E 33 3029804899

def blocks {E : Type} [Zero E] (before root first second third fourth fifth : List Move)
    (k : ℕ) : Cells E :=
  if k ≤ 75 then cellsOf before k
  else if k ≤ 149 then cellsOf root (k - 76)
  else if k = 150 then cellsOf [] 0
  else if k ≤ 223 then cellsOf first (k - 151)
  else if k ≤ 310 then cellsOf second (k - 224)
  else if k ≤ 395 then cellsOf third (k - 311)
  else if k ≤ 473 then cellsOf fourth (k - 396)
  else if k ≤ 567 then cellsOf fifth (k - 474)
  else cellsOf [] 0

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (early : List Move)
    (pub : Public) (proof : ByteArray) (ms : Array Message)

def cells (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (early : List Move)
    (pub : Public) (proof : ByteArray) (ms : Array Message) :=
  blocks (E := E) early (rootMoves pub proof ms E) (foldMoves pub proof ms E 1)
    (joinedMoves pub proof ms E (some .third)) (joinedMoves pub proof ms E (some .fourth))
    (joinedMoves pub proof ms E (some .fifth)) (joinedMoves pub proof ms E none)

structure Slices (c : ℕ → Cells E) : Prop where
  prefixCells : ∀ j ≤ 75, c j = cellsOf early j
  rootCells : ∀ j ≤ 73, c (76 + j) = cellsOf (rootMoves pub proof ms E) j
  first : ∀ j ≤ 72, c (151 + j) = cellsOf (foldMoves pub proof ms E 1) j
  second : ∀ j ≤ 86, c (224 + j) = cellsOf (joinedMoves pub proof ms E (some .third)) j
  third : ∀ j ≤ 84, c (311 + j) = cellsOf (joinedMoves pub proof ms E (some .fourth)) j
  fourth : ∀ j ≤ 77, c (396 + j) = cellsOf (joinedMoves pub proof ms E (some .fifth)) j
  fifth : ∀ j ≤ 93, c (474 + j) = cellsOf (joinedMoves pub proof ms E none) j

theorem slices : Slices early pub proof ms (cells E early pub proof ms) := by
  constructor <;> intro j bound <;> unfold cells blocks <;> split_ifs <;> try omega
  all_goals simp only [Nat.add_sub_cancel_left]

theorem Slices.congr {c c' : ℕ → Cells E} (h : Slices early pub proof ms c)
    (eq : ∀ k ≤ 567, c' k = c k) : Slices early pub proof ms c' := by
  constructor <;> intro j bound <;> rw [eq _ (by omega)]
  · exact h.prefixCells j bound
  · exact h.rootCells j bound
  · exact h.first j bound
  · exact h.second j bound
  · exact h.third j bound
  · exact h.fourth j bound
  · exact h.fifth j bound

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.slices
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.Slices.congr

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
