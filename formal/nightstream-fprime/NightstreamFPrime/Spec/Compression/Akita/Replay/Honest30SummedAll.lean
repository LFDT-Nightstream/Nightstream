import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed

/-! The plain sum-check rounds of each level of a row of `key30.aks` in the first-stop form
`SummedBefore30`, on the bytes of given wire messages, from the level lemmas (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Theorem 3.3, Theorem 10.9 and Section 10.3).

- `summedBefore30_of_levels`: the levels 1 and 2 are `summed30₁` and `summed30₂`; the root and the
  levels 3 to 6 are named hypotheses in the form of a level lemma: a run with no stop before
  `limitAt k` and, from the stage of the claim of the level, the claim of the replay give
  `Summed30At … k ℓ`. The claim of each level is the field of `reads30Upto_bytes` at the stage
  of its claim, whose `Summed30` is the levels below it at this stage: an induction on the
  levels. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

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

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- The plain rounds of each level in the first-stop form: on the bytes `bytesOf30` of the wire
messages `wires` with `Fit30`, `Responds30`, the work event `Worked30` and the pools
`PoolsBefore30`, and a transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire
messages up to 587 are `wires` and whose answers before 587 are `reply30` on the replay, with the
hypotheses of `reads30Upto_bytes`, `SummedBefore30` holds when the root and the levels 3 to 6 have
their level lemmas: `summed₀`, `summed₃` .. `summed₆`. The levels 1 and 2 are `summed30₁` and
`summed30₂`. -/
theorem summedBefore30_of_levels {full : Array Fq}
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
    (summed₃ : ∀ k, (ranTo k) → (236 ≤ k → (point.wire 236).data.claim₃ = (noteOf).claim₃) →
      Summed30At pub placedProof placedMsgs wires k 3)
    (summed₄ : ∀ k, (ranTo k) → (319 ≤ k → (point.wire 319).data.claim₄ = (noteOf).claim₄) →
      Summed30At pub placedProof placedMsgs wires k 4)
    (summed₅ : ∀ k, (ranTo k) → (398 ≤ k → (point.wire 398).data.claim₅ = (noteOf).claim₅) →
      Summed30At pub placedProof placedMsgs wires k 5)
    (summed₆ : ∀ k, (ranTo k) → (492 ≤ k → (point.wire 492).data.claim₆ = (noteOf).claim₆) →
      Summed30At pub placedProof placedMsgs wires k 6) :
    SummedBefore30 pub placedProof placedMsgs wires := by
  have readsAt : ∀ s, s ≤ 587 → (ranTo s) → Summed30 pub placedProof placedMsgs wires s →
      Reads30Upto pub placedProof placedMsgs (lastRows30 r (wires 493).data)
        (lastPartial30 r (wires 586).data) s fun j => (point.wire j).data :=
    fun s inside ran summed => reads30Upto_bytes member layout scripted fit block block₁ block₂
      block₃ block₄ block₅ block₆ blockL (lastRows30 r (wires 493).data)
      (lastPartial30 r (wires 586).data) slots injective injective₁ injective₂ injective₃
      injective₄ injective₅ injective₆ long inside (fun j _ => wired j (by omega))
      (fun j _ below => answered j below) ran points values expanded committed valued placed
      registered sent summed accepts rfl rfl fits matrixed
  have level₀ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 0 :=
    fun k ran => summed₀ k ran fun le =>
      (readsAt 1 (by decide) (ranTo_mono pub placedProof placedMsgs le ran) fun ℓ low => by
        fin_cases ℓ <;> exact absurd low (by decide)).claim le_rfl
  have level₁ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 1 := by
    intro k ran
    by_cases early : k < 142
    · exact summed30At_of_late fun k' i n marked => by
        have := plain30_in (plainIn30_of₁ member) marked
        have first88 : first30 (1 : Fin 7) = 88 := rfl
        omega
    have ran87 := ranTo_mono pub placedProof placedMsgs (show 87 ≤ k by omega) ran
    have reads := readsAt 87 (by decide) ran87 fun ℓ low => by
      fin_cases ℓ
      · exact level₀ 87 ran87
      all_goals exact absurd low (by decide)
    exact summed30₁ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL terminalSetup responds worked pools slots injective₁ long wired answered (expanded 1)
      (reads.claim₁ (by decide)) accepts ran
  have level₂ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 2 := by
    intro k ran
    by_cases early : k < 215
    · exact summed30At_of_late fun k' i n marked => by
        have := plain30_in (plainIn30_of₂ member) marked
        have first167 : first30 (2 : Fin 7) = 167 := rfl
        omega
    have ran166 := ranTo_mono pub placedProof placedMsgs (show 166 ≤ k by omega) ran
    have reads := readsAt 166 (by decide) ran166 fun ℓ low => by
      fin_cases ℓ
      · exact level₀ 166 ran166
      · exact level₁ 166 ran166
      all_goals exact absurd low (by decide)
    exact summed30₂ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL terminalSetup responds worked pools slots injective₂ long wired answered (expanded 2)
      (reads.claim₂ (by decide)) accepts ran
  have level₃ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 3 :=
    fun k ran => summed₃ k ran fun le => by
      have ran236 := ranTo_mono pub placedProof placedMsgs le ran
      refine (readsAt 236 (by decide) ran236 fun ℓ low => ?_).claim₃ le_rfl
      fin_cases ℓ
      · exact level₀ 236 ran236
      · exact level₁ 236 ran236
      · exact level₂ 236 ran236
      all_goals exact absurd low (by decide)
  have level₄ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 4 :=
    fun k ran => summed₄ k ran fun le => by
      have ran319 := ranTo_mono pub placedProof placedMsgs le ran
      refine (readsAt 319 (by decide) ran319 fun ℓ low => ?_).claim₄ le_rfl
      fin_cases ℓ
      · exact level₀ 319 ran319
      · exact level₁ 319 ran319
      · exact level₂ 319 ran319
      · exact level₃ 319 ran319
      all_goals exact absurd low (by decide)
  have level₅ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 5 :=
    fun k ran => summed₅ k ran fun le => by
      have ran398 := ranTo_mono pub placedProof placedMsgs le ran
      refine (readsAt 398 (by decide) ran398 fun ℓ low => ?_).claim₅ le_rfl
      fin_cases ℓ
      · exact level₀ 398 ran398
      · exact level₁ 398 ran398
      · exact level₂ 398 ran398
      · exact level₃ 398 ran398
      · exact level₄ 398 ran398
      all_goals exact absurd low (by decide)
  have level₆ : ∀ k, (ranTo k) → Summed30At pub placedProof placedMsgs wires k 6 :=
    fun k ran => summed₆ k ran fun le => by
      have ran492 := ranTo_mono pub placedProof placedMsgs le ran
      refine (readsAt 492 (by decide) ran492 fun ℓ low => ?_).claim₆ le_rfl
      fin_cases ℓ
      · exact level₀ 492 ran492
      · exact level₁ 492 ran492
      · exact level₂ 492 ran492
      · exact level₃ 492 ran492
      · exact level₄ 492 ran492
      · exact level₅ 492 ran492
      · exact absurd low (by decide)
  intro k ran ℓ _
  fin_cases ℓ
  · exact level₀ k ran
  · exact level₁ k ran
  · exact level₂ k ran
  · exact level₃ k ran
  · exact level₄ k ran
  · exact level₅ k ran
  · exact level₆ k ran

end All

end NightstreamFPrime.Spec.Compression.Akita.Replay
