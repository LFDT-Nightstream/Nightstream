import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Complete
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Stage3
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Fused3
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Tensor3
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30RangeAll

/-! Byte-level completeness of the byte verifier for given wire messages of a row of `key30.aks`
with no open check: the first stop of the replay of their bytes is impossible at each check
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.9 with (155)).

- `checksOpen30_closed`: the lists of the theorems of the checks inside the levels, joined, are a
  permutation of `checksOpen30` (closed fact).
- `checksOpen30_pass`: the steps of the 32 checks of `checksOpen30` pass after a run with no stop
  before them: `fused30₀_passes`, `stage3End30_passes` (root), `fused30₁_passes`,
  `fused30₂_passes` (`Replay/Honest30Last.lean`), `fused30₃_passes` .. `fused30₆_passes`,
  `tensor30₃_passes` .. `tensor30₆_passes` and `rangeChecks30_pass`.
- `verifyOpen_accept_of_wires30_closed`: `verifyOpen_accept_of_wires30` with `checksOpen30_pass`
  in place of its hypothesis `checks`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix)

open Replayer

/-- The lists of the theorems of the checks inside the levels, joined, are a permutation of
`checksOpen30`: each check is closed once. -/
theorem checksOpen30_closed : List.Perm checksOpen30
    ([276] ++ [527] ++ [747] ++ [949] ++ [1204] ++ [1509] ++ [1812] ++ [954, 1012] ++
      [1209, 1264] ++ [1514, 1566] ++ [1817, 1869] ++ [275] ++ rangeChecks30) := by
  decide +kernel

section Closed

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

/-- The steps of the 32 checks of `checksOpen30` pass after a run with no stop before them. -/
theorem checksOpen30_pass (slots : 28 ≤ Fintype.card Coord)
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
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    StepsPass30 pub placedProof placedMsgs checksOpen30 := by
  have root := fused30₀_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have last₁ := fused30₁_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have last₂ := fused30₂_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have last₃ := fused30₃_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have last₄ := fused30₄_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have last₅ := fused30₅_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have last₆ := fused30₆_passes member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered points values expanded committed valued placed registered sent summed
    accepts fits matrixed
  have tensor₃ := tensor30₃_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ long wired answered points values expanded committed valued placed registered sent
    summed accepts fits matrixed
  have tensor₄ := tensor30₄_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ long wired answered points values expanded committed valued placed registered sent
    summed accepts fits matrixed
  have tensor₅ := tensor30₅_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ long wired answered points values expanded committed valued placed registered sent
    summed accepts fits matrixed
  have tensor₆ := tensor30₆_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ long wired answered points values expanded committed valued placed registered sent
    summed accepts fits matrixed
  have stage3 := stage3End30_passes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ long wired answered points values expanded committed valued placed registered sent
    summed accepts fits matrixed
  have ranges := rangeChecks30_pass member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    long wired answered summed accepts
  exact stepsPass30_mono (stepsPass30_append (stepsPass30_append (stepsPass30_append
    (stepsPass30_append (stepsPass30_append (stepsPass30_append (stepsPass30_append
      (stepsPass30_append (stepsPass30_append (stepsPass30_append (stepsPass30_append
        (stepsPass30_append root last₁) last₂) last₃) last₄) last₅) last₆) tensor₃) tensor₄)
          tensor₅) tensor₆) stage3) ranges) fun _ inside => checksOpen30_closed.mem_iff.mp inside

/-- Byte-level completeness of the byte verifier for given wire messages of a row of `key30.aks`
with no open check: `verifyOpen_accept_of_wires30` with the steps of the 32 checks of
`checksOpen30` from `checksOpen30_pass`. For a public input with the layout `layout30 r`, the
checked shape and the setup prefixes, wire messages `wires` with `Fit30` and `Responds30`, and a
transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire messages up to 587 are
`wires` and whose answers before 587 are `reply30` on the replay of the bytes `bytesOf30`, the
byte verifier `verifyOpen` accepts these bytes. Named hypotheses: the statement of the public
input at the wire message 0 (`committed`, `valued`, `placed`), `Registered30`, `Sent30`,
`Golomb.Fits` of the response of the wire message 587, the matrix `matrixed`, and in the
first-stop form the plain rounds `SummedBefore30`, the work event `Worked30` and the pools
`PoolsBefore30`. -/
theorem verifyOpen_accept_of_wires30_closed (shaped : pub.shaped = true) {full : Array Fq}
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
    (pools : PoolsBefore30 pub placedProof placedMsgs) :
    verifyOpen pub placedProof = .verdict .accept :=
  verifyOpen_accept_of_wires30 member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL shaped terminalSetup expanded points values responds slots injective injective₁
    injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL long wired answered committed
    valued placed registered sent summed accepts fits matrixed worked pools
    (checksOpen30_pass member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
      wired answered points values expanded committed valued placed registered sent summed accepts
      fits matrixed)

end Closed

end NightstreamFPrime.Spec.Compression.Akita.Replay
