import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Norm6

/-! The checks of the range proofs of the levels 1 to 6 of the replay of the bytes of given wire
messages of a row of `key30.aks` pass at a first stop (Akita revision `d50f700`, `verify_fold` of
`fold/mod.rs`, `stages/stage1.rs` and `verify_physical_l2_norm`; ePrint 2026/1983, revision of
2026-11-23, Figure 6, Section 6.3 and Section 7.3).

- `rangeChecks30`: the 16 checks of `checksOpen30` in the range proofs of the levels 1 to 6: the
  checks `range.k.end` of the product stages (369, 607, 821, 1082, 1331, 1388, 1634, 1691), the
  checks `range.leaf.end` of the levels 1 to 4 (447, 676, 884, 1142), and the checks
  `norm.integer` and `norm.end` of the levels 5 and 6 (1449, 1450, 1752, 1753).
- `rangeChecks30_pass`: on the bytes `bytesOf30` of the wire messages `wires` and a transcript of
  `tower30` that `Key30.Tower.accepts` accepts, whose wire messages are `wires` and whose answers
  are `reply30` on the replay, the step of each of these checks passes after a run with no stop
  before it. Named hypothesis: the plain rounds in the first-stop form `SummedBefore30`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix)

open Replayer

/-- The 16 checks of the range proofs of the levels 1 to 6 in `checksOpen30`. -/
def rangeChecks30 : List ℕ :=
  [369, 447, 607, 676, 821, 884, 1082, 1142, 1331, 1388, 1449, 1450, 1634, 1691, 1752, 1753]

section All

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

include member layout scripted fit

/-- The steps of the 16 checks of the range proofs of the levels 1 to 6 pass after a run with no
stop before them. -/
theorem rangeChecks30_pass (slots : 28 ≤ Fintype.card Coord)
    (injective₁ : Function.Injective block₁) (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃) (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs rangeChecks30 := by
  intro i inside
  simp only [rangeChecks30, List.mem_cons, List.mem_nil_iff, or_false] at inside
  rcases inside with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl
  · exact stage30₁_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots injective₁ long wired answered summed accepts _ List.mem_cons_self
  · exact range30₁_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots injective₁ long wired answered summed accepts _ List.mem_cons_self
  · exact stage30₂_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ (tower30_shared member pub) rfl slots injective₂ long wired answered summed accepts _
      List.mem_cons_self
  · exact range30₂_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ (tower30_shared member pub) rfl slots injective₂ long wired answered summed accepts _
      List.mem_cons_self
  · exact stage30₃_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ (tower30_shared member pub) rfl slots injective₃ long wired answered summed accepts _
      List.mem_cons_self
  · exact range30₃_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ (tower30_shared member pub) rfl slots injective₃ long wired answered summed accepts _
      List.mem_cons_self
  · exact stage30₄_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ (tower30_shared member pub) rfl slots injective₄ long wired answered summed accepts _
      List.mem_cons_self
  · exact range30₄_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ (tower30_shared member pub) rfl slots injective₄ long wired answered summed accepts _
      List.mem_cons_self
  · exact stageZero30₅_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₅ long wired answered summed
      accepts _ List.mem_cons_self
  · exact stageOne30₅_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₅ long wired answered summed
      accepts _ List.mem_cons_self
  · exact energy30₅_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₅ long wired answered summed
      accepts _ List.mem_cons_self
  · exact norm30₅_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₅ long wired answered summed
      accepts _ List.mem_cons_self
  · exact stageZero30₆_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₆ long wired answered summed
      accepts _ List.mem_cons_self
  · exact stageOne30₆_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₆ long wired answered summed
      accepts _ List.mem_cons_self
  · exact energy30₆_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₆ long wired answered summed
      accepts _ List.mem_cons_self
  · exact norm30₆_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL _ (tower30_shared member pub) rfl slots injective₆ long wired answered summed
      accepts _ List.mem_cons_self

end All

end NightstreamFPrime.Spec.Compression.Akita.Replay
