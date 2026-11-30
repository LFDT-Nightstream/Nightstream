import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestSends
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Back

/-! The slots of the paths of the levels of a row of `key30.aks` on the skeleton (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4 and Section 10.3; `pathAt30` of
`Replay/Path30.lean`, `extRow30` and `cellIndex30` of `Replay/Honest30Bytes.lean`).

- `extKind`: the form of the elements of `.exts key` in `extRow30`, from the key and the folds.
- `sends30 r ℓ`: the slots of `pathAt30 … ℓ` (`pathSlots` with the fold `fold30 r ℓ` and the
  part `after30 r ℓ`), from the stage `first30 ℓ`.
- `writer30`, `opFits30`, `slotFits30`: the check of one slot on the skeleton of `layout30 r`.
  The first operation that writes the key of the slot is its reading operation (`.exts` with the
  count of the slot and the form `extKind` of the slot, or `.integer`), in the stage of the slot;
  its cell is the index of the slot; and no other operation before `last30 r ℓ` writes the key.
- `sendsChecked30 r ℓ`: the check of each slot of the level, with the rounds of the fold and of
  the part after it positive. `sends30_w26_0` to `sends30_w27_6` are the kernel computations, and
  `sendsChecked30_of` joins them. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The form of the elements of the reading operation `.exts key` in `extRow30`: a vector for a
round of the range proof and for the claims of the children, a plain round for the other rounds,
the pair of `tensor.partials`, the first element of the pair for `norm.virtual_evaluations`, the
second element for `range.image` of a level on the Euclidean route, and one element else. -/
def extKind (folds : List Fold) (key : Key) : Kind :=
  if key.site.endsWith ".round" then
    if key.site.startsWith "range." then .listed else .plain
  else if key.site.endsWith ".children" then .listed
  else if key.site = "tensor.partials" then .pair
  else if key.site = "norm.virtual_evaluations" then .left
  else if key.site = "range.image" ∧
      ((folds[key.level]?).map Fold.euclidean).getD false = true then .right
  else .single

/-- The slots of the path `pathAt30` of the level `ℓ` of `layout30 r` from the stage
`first30 ℓ`. -/
def sends30 (r : Key30.Row) (ℓ : Fin 7) : List Slot :=
  pathSlots ℓ (fold30 r ℓ).euclidean (fold30 r ℓ).compressed (fold30 r ℓ).vars (fold30 r ℓ)
    ((productStages (fold30 r ℓ).logBasis).map (·.1)).zipIdx (afterSlots ℓ (after30 r ℓ))
    (first30 ℓ)

/-- The index of the first operation of the skeleton of `layout30 r` that writes the key. -/
def writer30 (r : Key30.Row) (key : Key) : ℕ :=
  (skeleton (layout30 r 0 0)).findIdx fun op => decide (key ∈ op.writes)

/-- The check of the reading operation of the slot: `.exts` of its key and its count, with at
least one element (two for a pair) and the form of the slot, or `.integer` of its key for the
kind `.integer`. -/
def opFits30 (r : Key30.Row) (x : Slot) : Option Op → Bool
  | some (.exts key count) => decide (key = x.key) && decide (count = x.count) &&
      decide (1 ≤ count) && decide (x.kind = .pair → 2 ≤ count) && decide (x.kind ≠ .integer) &&
      decide (extKind (layout30 r 0 0).folds x.key = x.kind)
  | some (.integer key) => decide (key = x.key) && decide (x.kind = .integer)
  | _ => false

/-- The check of one slot of the level `ℓ` on the skeleton of `layout30 r`: the first operation
that writes its key is its reading operation in the stage of the slot, the cell of the key is the
index of the slot, and no operation after it and before `last30 r ℓ` writes the key. -/
def slotFits30 (r : Key30.Row) (ℓ : Fin 7) (x : Slot) : Bool :=
  opFits30 r x (skeleton (layout30 r 0 0))[writer30 r x.key]? &&
    decide (stageAt (skeleton (layout30 r 0 0)) (writer30 r x.key) = x.stage) &&
    decide (cellIndex30 x.key = x.index) && decide (x.index < 4) &&
    frees ((skeleton (layout30 r 0 0)).zipIdx.take (writer30 r x.key)) [x.key] [] &&
    heldOn (layout30 r 0 0) (writer30 r x.key + 1) (last30 r ℓ) [x.key]

/-- The check of the slots of the level `ℓ`, with the rounds of its fold and of the part after
the fold positive. -/
def sendsChecked30 (r : Key30.Row) (ℓ : Fin 7) : Bool :=
  decide (0 < (fold30 r ℓ).vars) && decide (0 < (after30 r ℓ).rounds) &&
    (sends30 r ℓ).all (slotFits30 r ℓ)

theorem sends30_w26_0 : sendsChecked30 Key30.w26 0 = true := by decide +kernel

theorem sends30_w26_1 : sendsChecked30 Key30.w26 1 = true := by decide +kernel

theorem sends30_w26_2 : sendsChecked30 Key30.w26 2 = true := by decide +kernel

theorem sends30_w26_3 : sendsChecked30 Key30.w26 3 = true := by decide +kernel

theorem sends30_w26_4 : sendsChecked30 Key30.w26 4 = true := by decide +kernel

theorem sends30_w26_5 : sendsChecked30 Key30.w26 5 = true := by decide +kernel

theorem sends30_w26_6 : sendsChecked30 Key30.w26 6 = true := by decide +kernel

theorem sends30_w27_0 : sendsChecked30 Key30.w27 0 = true := by decide +kernel

theorem sends30_w27_1 : sendsChecked30 Key30.w27 1 = true := by decide +kernel

theorem sends30_w27_2 : sendsChecked30 Key30.w27 2 = true := by decide +kernel

theorem sends30_w27_3 : sendsChecked30 Key30.w27 3 = true := by decide +kernel

theorem sends30_w27_4 : sendsChecked30 Key30.w27 4 = true := by decide +kernel

theorem sends30_w27_5 : sendsChecked30 Key30.w27 5 = true := by decide +kernel

theorem sends30_w27_6 : sendsChecked30 Key30.w27 6 = true := by decide +kernel

theorem sendsChecked30_of {r : Key30.Row} (member : r ∈ Key30.rows) (ℓ : Fin 7) :
    sendsChecked30 r ℓ = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · match ℓ with
    | 0 => exact sends30_w26_0
    | 1 => exact sends30_w26_1
    | 2 => exact sends30_w26_2
    | 3 => exact sends30_w26_3
    | 4 => exact sends30_w26_4
    | 5 => exact sends30_w26_5
    | 6 => exact sends30_w26_6
  · match ℓ with
    | 0 => exact sends30_w27_0
    | 1 => exact sends30_w27_1
    | 2 => exact sends30_w27_2
    | 3 => exact sends30_w27_3
    | 4 => exact sends30_w27_4
    | 5 => exact sends30_w27_5
    | 6 => exact sends30_w27_6

end NightstreamFPrime.Spec.Compression.Akita.Replay
