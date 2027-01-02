import ProtogaLattice.Implementation.FPrime.TwoSlot.RLayout
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRKeyCalls
import ProtogaLattice.Proofs.Circuits.Assembly.CellBound

/-!
# Variant R: the key digest's calls from the terms of the step circuits' rows

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`keyCalls` (`Proofs.IVC.Scheme.TwoSlotRKeyCalls`) counts a kind's digest by the words of its
constraint system, which hold the nonzero cells of four matrices on `2^ℓz` columns. A step
circuit of variant R is the link rows, the kind's rows and the application's block, so its words
are bounded by the terms that those rows are written with (`Proofs.Circuits.Assembly.CellBound`).

* `cs_rStepIVC`: a kind's constraint system is the linked CCS of its rows and the block.
* `rCellBound`, `length_ccsWords_rStepIVC_le`: **its words are at most 170 and three for each
  term of the kind's rows and the block's**, with one term for each form's constant.

No theorem bounds `cellBound` of a kind's rows by a number: the size theorems of the step
circuits count rows and columns, and a form's terms grow through the gadgets' sums.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (T : RConsts) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))

/-- A kind's constraint system is the linked CCS of that kind's rows and the block. -/
theorem cs_rStepIVC (kind : CircuitKind) :
    (rStepIVC X h8 G T Ms lays words).cs kind =
      linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (rBlock (G kind) T (Ms kind)) (2 ^ ℓz) := by
  cases kind <;> rfl

/-- The terms that bound a kind's cells: its rows' and its block's. -/
def rCellBound (kind : CircuitKind) : ℕ :=
  cellBound (rRows (G kind) T (Ms kind)) + cellBound (kindBlock X kind).rows

/-- **A kind's constraint system is at most 170 words and three for each term of the kind's rows
and the block's.** -/
theorem length_ccsWords_rStepIVC_le (kind : CircuitKind) :
    (ccsWords ((rStepIVC X h8 G T Ms lays words).cs kind)).length ≤
      170 + 3 * rCellBound X h8 G T Ms kind := by
  have h := length_ccsWords_linkedCCS_le (q := Q) (2 ^ (ℓ₀ + ℓ₁)) 4
    (rBlock (G kind) T (Ms kind)) (2 ^ ℓz)
  have hb : cellBound (rBlock (G kind) T (Ms kind)) ≤
      cellBound (rRows (G kind) T (Ms kind)) + cellBound (kindBlock X kind).rows :=
    cellBound_assemble_le _ _ _ _
  rw [cs_rStepIVC, rCellBound]
  omega

end ProtogaLattice.Exec.Circuit.TwoSlotStep
