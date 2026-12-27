import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneRows

/-!
# The size of the closing lane of the register

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, sections 3 and 9. Exact
counts of the closing lane's rows and columns in the register, at any public inputs, and their
values at variant R's sizes with 134 openings a kind. The degree of a row's polynomial is
`rowGate_totalDegree`, and the degree of the batch's combination `RowLane.batch_degree`.

* `closeRegisterFC_sized`, `closeRows_length`, `closeWidth_eq`: **the lane's size**: the
  closing lane's own columns, and eleven rows more than its rows.
* `closeAccWidth_r`, `closeInputWidth_r`: 1,980 columns a running accumulator and 57,768 input
  columns at variant R's sizes.
* `closeRegister_r_134`: **at variant R's sizes** the lane has 57,768 input columns, 860,880
  of its own and 866,946 rows.
* `closeRegister_fits`: **the lane fits its part of the main table**: its 918,648 cells and its
  rows are below `2^20`, and 129 step lanes of `2^21` cells, the closing lane's cells and two
  accumulators of `2^24` cells are within `2^29`.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
open FormalCircuit

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

section Size

variable {r : ℕ} [Fact (NonSquare Q r)] {M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ}
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (C : RConsts)
  (T : SpongeTree (ZMod Q) 4) {cap m' ν h tq : ℕ} (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)
  (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq)

omit [Fact (NonSquare Q r)] in
/-- **The closing lane of the register takes the closing lane's columns and eleven rows more**,
from any start and at any public inputs. -/
theorem closeRegisterFC_sized [CloseMode T] :
    (closeRegisterFC (cap := cap) (h := h) X C T hT hT2 key P).Sized
      (closeLaneWidth T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq)
      (closeLaneHeight T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq + 11) := by
  have shown : (closeShownFC (cap := cap) (h := h) X C T hT hT2 key P).Sized
      (closeLaneWidth T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq + (0 + 0))
      (closeLaneHeight T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq + (1 + 1)) := by
    unfold closeShownFC
    refine (closeLaneFC_sized X C T hT hT2 _).andThen fun _ => ?_
    exact (condEqCircuit_sized _ _ _).andThen fun _ => condEqCircuit_sized _ _ _
  have last : (closeLastFC (cap := cap) (h := h) (tq := tq) X T).Sized (0 + (4 * 0 + 4 * 0))
      (1 + (4 * 1 + 4 * 1)) := by
    unfold closeLastFC
    refine (eqCircuit_sized _ _).andThen fun _ => ?_
    exact (eachFC_sized _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ =>
      eachFC_sized _ fun _ => condEqCircuit_sized _ _ _
  have sized : (closeRegisterFC (cap := cap) (h := h) X C T hT hT2 key P).Sized
      (closeLaneWidth T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq + (0 + 0) +
        (0 + (4 * 0 + 4 * 0)))
      (closeLaneHeight T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq + (1 + 1) +
        (1 + (4 * 1 + 4 * 1))) :=
    shown.andThen fun _ => last
  exact sized.congr (by omega) (by omega)

omit [Fact (NonSquare Q r)] in
/-- **The lane's rows.** -/
theorem closeRows_length [CloseMode T] :
    (closeRows (cap := cap) (h := h) X C T hT hT2 key P).length =
      closeLaneHeight T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq + 11 :=
  (closeRegisterFC_sized X C T hT hT2 key P).rows _

omit [Fact (NonSquare Q r)] in
/-- **The lane's own columns.** -/
theorem closeWidth_eq [CloseMode T] :
    closeWidth (cap := cap) (h := h) X C T hT hT2 key P =
      closeLaneWidth T 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t X.zw X.w cap (4 + 4) m' (4 + 4) ν h tq :=
  (closeRegisterFC_sized X C T hT hT2 key P).width _

end Size

/-! ## Variant R's sizes -/

/-- A running accumulator at variant R's sizes is 1,980 columns. -/
theorem closeAccWidth_r (r : ℕ) : closeAccWidth r 17 6 20 3 1 = 1980 := by
  simp only [closeAccWidth, laneAccSlot, Slot.pair, Slot.vec, Slot.map, rSlot, eSlot]

/-- **The lane's input columns at variant R's sizes**, with 134 openings a kind: a hash of 4
elements, the bit, two running accumulators of 1,980, two side states of 13, two kinds of
26,880, and 17 of the last step. -/
theorem closeInputWidth_r (r : ℕ) (T : SpongeTree (ZMod Q) 4) (ha : T.arity = 3)
    (hw : T.width = 4) (hd : T.digest = 4) :
    closeInputWidth r 17 6 20 3 1 T 4 64 16 134 = 57768 := by
  unfold closeInputWidth closeLastBase closeSideBase closeKindBlock
  rw [closeAccWidth_r, ha, hw, hd]

section R

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ}
  (X : LaneTwoSlotIVC Q r 64 M 17 6 20 ℓz 4 3 1) (C : RConsts) (T : SpongeTree (ZMod Q) 4)
  (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q) (key : Slots (Fin 4 → Fin Q))
  (P : ClosePublic (Fq4 Q r) X.zw 26 25 134)

omit [Fact (NonSquare Q r)] in
/-- **The closing lane of the register at variant R's sizes**, with 134 openings a kind and
at any public inputs: 57,768 input columns, 860,880 of its own and 866,946 rows. -/
theorem closeRegister_r_134 (hzw : X.zw = 4) (hXw : X.w = 4) (ha : T.arity = 3)
    (hw : T.width = 4) (hd : T.digest = 4) :
    closeInputWidth r 17 6 20 3 1 T X.w 64 16 134 = 57768 ∧
      closeWidth (cap := 64) (h := 16) X C T hT hT2 key P = 860880 ∧
      (closeRows (cap := 64) (h := 16) X C T hT hT2 key P).length = 866946 := by
  obtain ⟨width, height, -⟩ := closeLane_r_134 T ha hw hd
  rw [closeWidth_eq, closeRows_length, hzw, hXw, width, height]
  exact ⟨closeInputWidth_r r T ha hw hd, rfl, rfl⟩

omit [Fact (NonSquare Q r)] in
/-- **The lane fits its part of the main table.** Its columns, 918,648 cells, and its rows are
below `2^20`, so 20 variables index either. With 129 step lanes of `2^21` cells and two
accumulators of `2^24` cells, the lane's cells are within the `2^29` cells of the main
table. -/
theorem closeRegister_fits (hzw : X.zw = 4) (hXw : X.w = 4) (ha : T.arity = 3)
    (hw : T.width = 4) (hd : T.digest = 4) :
    closeInputWidth r 17 6 20 3 1 T X.w 64 16 134 +
        closeWidth (cap := 64) (h := 16) X C T hT hT2 key P = 918648 ∧
      918648 ≤ 2 ^ 20 ∧
      (closeRows (cap := 64) (h := 16) X C T hT hT2 key P).length ≤ 2 ^ 20 ∧
      129 * 2 ^ 21 + (closeInputWidth r 17 6 20 3 1 T X.w 64 16 134 +
        closeWidth (cap := 64) (h := 16) X C T hT hT2 key P) + 2 * 2 ^ 24 ≤ 2 ^ 29 := by
  obtain ⟨inputs, own, rows⟩ := closeRegister_r_134 X C T hT hT2 key P hzw hXw ha hw hd
  rw [inputs, own, rows]
  norm_num

omit [Fact (NonSquare Q r)] in
/-- **The ideal closing lane of the register at variant R's sizes**, with 134 positions a kind
and at any public inputs: 57,768 input columns, 126,024 of its own and 131,018 rows. -/
theorem closeRegister_ideal_r_134 (hzw : X.zw = 4) (hXw : X.w = 4) (ha : T.arity = 3)
    (hw : T.width = 4) (hd : T.digest = 4) :
    closeInputWidth r 17 6 20 3 1 T X.w 64 16 134 = 57768 ∧
      closeWidth (mode := .ideal) (cap := 64) (h := 16) X C T hT hT2 key P = 126024 ∧
      (closeRows (mode := .ideal) (cap := 64) (h := 16) X C T hT hT2 key P).length =
        131018 := by
  obtain ⟨width, height, -⟩ := closeLane_ideal_r_134 T ha hd
  rw [closeWidth_eq, closeRows_length, hzw, hXw, width, height]
  exact ⟨closeInputWidth_r r T ha hw hd, rfl, rfl⟩

omit [Fact (NonSquare Q r)] in
/-- **The ideal lane fits the part of the main table that the deployed lane has.** Its
columns, 183,792 cells, and its rows are below `2^20`. -/
theorem closeRegister_ideal_fits (hzw : X.zw = 4) (hXw : X.w = 4) (ha : T.arity = 3)
    (hw : T.width = 4) (hd : T.digest = 4) :
    closeInputWidth r 17 6 20 3 1 T X.w 64 16 134 +
        closeWidth (mode := .ideal) (cap := 64) (h := 16) X C T hT hT2 key P = 183792 ∧
      183792 ≤ 2 ^ 20 ∧
      (closeRows (mode := .ideal) (cap := 64) (h := 16) X C T hT hT2 key P).length ≤ 2 ^ 20 ∧
      129 * 2 ^ 21 + (closeInputWidth r 17 6 20 3 1 T X.w 64 16 134 +
        closeWidth (mode := .ideal) (cap := 64) (h := 16) X C T hT hT2 key P) + 2 * 2 ^ 24 ≤
          2 ^ 29 := by
  obtain ⟨inputs, own, rows⟩ :=
    closeRegister_ideal_r_134 X C T hT hT2 key P hzw hXw ha hw hd
  rw [inputs, own, rows]
  norm_num

end R

end ProtogaLattice.Exec.Circuit.TwoSlotStep
