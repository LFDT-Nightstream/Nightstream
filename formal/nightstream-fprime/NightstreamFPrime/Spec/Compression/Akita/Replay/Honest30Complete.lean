import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Range0

/-! Byte-level completeness of the byte verifier for given wire messages of a row of `key30.aks`,
by the first stop of the replay of their bytes (Akita revision `d50f700`; ePrint 2026/1983,
revision of 2026-11-23, Theorem 10.9 with (155)).

- `checksOpen30`: the 32 checks of `checks30` other than the range check of the root (109).
  `stepsPass30_mono`: `StepsPass30` of a list gives it for each part of the list.
- `verifyOpen_accept_of_wires30`: for a public input of `layout30 r` with the checked shape and
  the setup prefixes, wire messages `wires` and a transcript of `tower30` that
  `Key30.Tower.accepts` accepts, whose wire messages are `wires` and whose answers are `reply30`
  on the replay of the bytes `bytesOf30`, `verifyOpen` accepts these bytes. The replay has no
  stop (`replay_none30`): a stop at the terminal (`terminal30_passes`) and at the range check of
  the root (`range30₀_passes`) is impossible, and the steps of the 32 checks of `checksOpen30`
  pass after a run with no stop before them by the named hypothesis `checks`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

/-- The 32 checks of `checks30` other than the range check `range.leaf.end` of the root (109). -/
def checksOpen30 : List ℕ :=
  [276, 527, 747, 949, 1204, 1509, 1812] ++ [954, 1209, 1514, 1817] ++
    [1012, 1264, 1566, 1869] ++ [275] ++
    [369, 447, 607, 676, 821, 884, 1082, 1142, 1331, 1388, 1449, 1450, 1634, 1691, 1752, 1753]

/-- `StepsPass30` of a list gives it for each list whose indices are in the list. -/
theorem stepsPass30_mono {pub : Public} {proof : ByteArray} {messages : Array Message}
    {indices indices' : List ℕ} (passes : StepsPass30 pub proof messages indices)
    (sub : ∀ i ∈ indices', i ∈ indices) : StepsPass30 pub proof messages indices' :=
  fun i inside => passes i (sub i inside)

section Complete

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

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- Byte-level completeness of the byte verifier for given wire messages of a row of `key30.aks`:
for a public input with the layout `layout30 r`, the checked shape and the setup prefixes, wire
messages `wires` with `Fit30` and `Responds30`, and a transcript of `tower30` that
`Key30.Tower.accepts` accepts, whose wire messages up to 587 are `wires` and whose answers before
587 are `reply30` on the replay of the bytes `bytesOf30`, the byte verifier `verifyOpen` accepts
these bytes. Named hypotheses: the statement of the public input at the wire message 0
(`committed`, `valued`, `placed`), `Registered30`, `Sent30`, `Golomb.Fits` of the response of the
wire message 587, the matrix `matrixed`, and in the first-stop form (a run with no stop before the
step or before `limitAt` of the stage) the plain rounds `SummedBefore30`, the work event
`Worked30`, the pools `PoolsBefore30`, and `checks`: the step of each of the 32 checks of
`checksOpen30` passes after a run with no stop before it. The mismatches, the stops of the works,
of the response nonces and of the pools, and the stops at the terminal and at the range check of
the root are proved impossible. -/
theorem verifyOpen_accept_of_wires30 (shaped : pub.shaped = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (responds : Responds30 pub respond) (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub))
    (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs)
    (checks : StepsPass30 pub placedProof placedMsgs checksOpen30) :
    verifyOpen pub placedProof = .verdict .accept := by
  have terminal := terminal30_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL terminalSetup slots injective injective₁ injective₂ injective₃ injective₄
    injective₅ injective₆ injectiveL long wired answered points values expanded committed valued
    placed registered sent summed accepts fits matrixed
  have range₀ := range30₀_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective long (fun j le => wired j (by omega))
    (fun j lt => answered j (by omega)) summed accepts
  exact (verifyOpen_accept_iff pub _).mpr ⟨shaped,
    (verifyProof_accept_iff30 member pub _ layout scripted terminalSetup).mpr
      ⟨_, decode_encode_place (dataFit_bytesOf30 fit),
        replay_none30 member layout scripted terminalSetup fit responds worked pools
          (stepsPass30_mono (stepsPass30_append (stepsPass30_append checks range₀) terminal)
            (by decide))⟩⟩

end Complete

end NightstreamFPrime.Spec.Compression.Akita.Replay
