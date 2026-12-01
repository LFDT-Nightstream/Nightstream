import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30SummedAll
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed3

/-! The plain sum-check rounds of each level of a row of `key30.aks` in the first-stop form
`SummedBefore30`, on the bytes of given wire messages, with the hypotheses of the first-stop
theorem `verifyOpen_accept_of_wires30_closed` (Akita revision `d50f700`; ePrint 2026/1983, revision
of 2026-11-23, Theorem 3.3, Theorem 10.9 and Section 10.3).

- `summedBefore30_wires`: `summedBefore30_of_levels` with the levels 3 and 4 from `summed30₃` and
  `summed30₄`. The root and the levels 5 and 6 stay named hypotheses in the form of a level lemma:
  their games check a value before the code checks it (the end of the fused sum-check of the root
  before Stage 3, `E_resp ≤ S_max` before the norm sum-check), so the checks of these levels do
  not follow the path of the code at the later plain rounds from a run with no stop before
  `limitAt k` alone. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

section Wires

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

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- The plain rounds of each level in the first-stop form, with the hypotheses of the first-stop
theorem `verifyOpen_accept_of_wires30_closed`: on the bytes `bytesOf30` of the wire messages
`wires` with `Fit30`, `Responds30`, the work event `Worked30` and the pools `PoolsBefore30`, and a
transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire messages up to 587 are
`wires` and whose answers before 587 are `reply30` on the replay, `SummedBefore30` holds when the
root and the levels 5 and 6 have their level lemmas `summed₀`, `summed₅`, `summed₆`. The levels 1
to 4 are `summed30₁` to `summed30₄`. -/
theorem summedBefore30_wires {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub))
    (summed₀ : ∀ k, (ranTo k) → (1 ≤ k → (point.wire 1).data.claim = (noteOf).claim) →
      Summed30At pub placedProof placedMsgs wires k 0)
    (summed₅ : ∀ k, (ranTo k) → (398 ≤ k → (point.wire 398).data.claim₅ = (noteOf).claim₅) →
      Summed30At pub placedProof placedMsgs wires k 5)
    (summed₆ : ∀ k, (ranTo k) → (492 ≤ k → (point.wire 492).data.claim₆ = (noteOf).claim₆) →
      Summed30At pub placedProof placedMsgs wires k 6) :
    SummedBefore30 pub placedProof placedMsgs wires := by
  refine summedBefore30_of_levels member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL terminalSetup responds worked pools slots injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ long wired answered points values expanded
    committed valued placed registered sent accepts fits matrixed summed₀ ?_ ?_ summed₅ summed₆
  · intro k ran claimed
    by_cases early : k < 281
    · exact summed30At_of_late fun k' i n marked => by
        have := plain30_inB (bands30_of member).1 marked
        have first237 : first30 (3 : Fin 7) = 237 := rfl
        omega
    · exact summed30₃ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
        blockL terminalSetup responds worked pools slots injective₃ long wired answered
        (expanded 3) (claimed (by omega)) accepts ran
  · intro k ran claimed
    by_cases early : k < 362
    · exact summed30At_of_late fun k' i n marked => by
        have := plain30_inB (bands30_of member).2.1 marked
        have first320 : first30 (4 : Fin 7) = 320 := rfl
        omega
    · exact summed30₄ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
        blockL terminalSetup responds worked pools slots injective₄ long wired answered
        (expanded 4) (claimed (by omega)) accepts ran

end Wires

end NightstreamFPrime.Spec.Compression.Akita.Replay
