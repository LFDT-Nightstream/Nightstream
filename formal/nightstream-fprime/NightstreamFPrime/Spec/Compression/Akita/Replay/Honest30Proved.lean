import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Theorem
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30SummedWires
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed0
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed56

/-! Byte-level completeness of the byte verifier of a row of `key30.aks` with the plain rounds of
all levels proved (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Theorem 10.9 with Lemma 10.7, (146), (150), (153) and (155)).

- `summedBefore30_closed`: `SummedBefore30` with the hypotheses of the first-stop theorem only:
  `summedBefore30_wires` with the level lemmas `summed30₀`, `summed30₅_wires` and
  `summed30₆_wires`.
- `verifyOpen_accept_of_wires30_summed`: the first-stop theorem for given wire messages
  (`verifyOpen_accept_of_wires30_closed`) with `summedBefore30_closed`.
- `verifyOpen_accept_honest30_summed`: `verifyOpen_accept_honest30` with
  `summedBefore30_closed` on the bytes of the model honest prover with the response nonce search.
- `key30_verify_complete_search`: the honest-prover theorem `VerifyCompleteSearch30`. -/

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

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- The plain rounds of each level in the first-stop form with the hypotheses of the first-stop
theorem only: `summedBefore30_wires` with the level lemmas of the root (`summed30₀`) and of the
levels 5 and 6 (`summed30₅_wires`, `summed30₆_wires`). -/
theorem summedBefore30_closed {full : Array Fq}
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
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    SummedBefore30 pub placedProof placedMsgs wires :=
  summedBefore30_wires member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL terminalSetup responds worked pools slots injective injective₁ injective₂ injective₃
    injective₄ injective₅ injective₆ long wired answered points values expanded committed valued
    placed registered sent accepts fits matrixed
    (summed30₀ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      terminalSetup responds worked pools slots injective long wired answered points values
      (expanded 0) accepts)
    (summed30₅_wires member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL terminalSetup responds worked pools slots injective₅ long wired answered (expanded 5)
      accepts)
    (summed30₆_wires member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL terminalSetup responds worked pools slots injective₆ long wired answered (expanded 6)
      accepts)

/-- The first-stop theorem of the byte verifier of a row of `key30.aks` for given wire messages
with the plain rounds of all levels proved: `verifyOpen_accept_of_wires30_closed` with
`summedBefore30_closed`. -/
theorem verifyOpen_accept_of_wires30_summed (shaped : pub.shaped = true) {full : Array Fq}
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
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub))
    (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) :
    verifyOpen pub placedProof = .verdict .accept :=
  verifyOpen_accept_of_wires30_closed member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL shaped terminalSetup expanded points values responds slots injective
    injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL long wired answered
    committed valued placed registered sent
    (summedBefore30_closed member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL terminalSetup responds worked pools slots injective injective₁ injective₂
      injective₃ injective₄ injective₅ injective₆ long wired answered points values expanded
      committed valued placed registered sent accepts fits matrixed)
    accepts fits matrixed worked pools

end Wires

section Honest

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {r : Key30.Row}
  (member : r ∈ Key30.rows) (pub : Public) (block : (Key30.root r).Block → Coord)
  (block₁ : (Key30.level₁ r).Block → Coord) (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  (total : ℕ) {tables : Fin 3 → Table} {places : Fin 3 → List E}

local notation "searchOf" =>
  search30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total tables places

local notation "tableOf" =>
  codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub

local notation "proofOf" => Key30.honest30 (searchOf) (tableOf)

local notation "dataOf" =>
  bytesOf30 r pub (proofOf) (workB30 E r pub (proofOf))
    fun j => Fin.val (Extract.Page.nonce ((proofOf) j))

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0 (dataOf)))

local notation "placedMsgs" => List.toArray (Encode.place pub.ops.toList 0 (dataOf))

local notation "pointOf" =>
  pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total (proofOf)

/-- Byte-level completeness of the byte verifier for the model honest prover `honest30` with the
response nonce search on the table `codeTableB30` with the plain rounds of all levels proved:
under `Admitted30`, the work event `PowFound30`, the field pools `PoolsField30` and a byte budget
`zMax` below `2^32`, the bytes of `honest30` fit the script and `verifyOpen` accepts them
(`verifyOpen_accept_honest30` with `summedBefore30_closed`). -/
theorem verifyOpen_accept_honest30_summed {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (shaped : pub.shaped = true) (scripted : script pub.layout pub.plan = .ok pub.ops)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (registered : Registered30 r pub)
    (default : pub.digest = Keccak.sha3_256)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) (long : 587 ≤ total)
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (stated : ∀ s : Replayer,
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).commit = (base30 r pub tables places).data.commit ∧
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).value = (base30 r pub tables places).data.value ∧
      (noteOf30 (E := E) r pub s (fun _ => 0) 0).point = (base30 r pub tables places).data.point)
    (admitted : Key30.Admitted30 (searchOf) (tableOf))
    (found : PowFound30 pub (placedProof) (placedMsgs))
    (fields : PoolsField30 pub (placedProof) (placedMsgs)) (small : zMax < 2 ^ 32) :
    Encode.DataFit pub.ops (dataOf) ∧ verifyOpen pub (placedProof) = .verdict .accept := by
  have inside : 586 < total := by omega
  have digests := digests_sha3 default
  have statedAt := stated30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total stated (placedProof) (placedMsgs)
    (lastRows30 r (Extract.Page.data ((proofOf) 493)))
    (lastPartial30 r (Extract.Page.data ((proofOf) 586)))
  have fit := fit30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    total layout scripted small digests injective injective₁ injective₂ injective₃ injective₄
    injective₅ injective₆ injectiveL inside live lengths admitted
  have responds := responds30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total layout scripted injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ injectiveL inside live lengths admitted
  have worked := worked30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total layout scripted small digests injective injective₁ injective₂ injective₃
    injective₄ injective₅ injective₆ injectiveL inside live lengths admitted found
  have pools := pools30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    total layout scripted small digests injective injective₁ injective₂ injective₃ injective₄
    injective₅ injective₆ injectiveL inside live lengths admitted fields
  have longP : 587 ≤ (pointOf).rest.length := by
    rw [pointB30_length E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total]
    exact long
  have wired : ∀ j ≤ 587, (pointOf).wire j = (proofOf) j := fun j le =>
    wired30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      (by omega)
  have answered := fun j (lt : j < 587) => answered30_honest E member pub block block₁ block₂
    block₃ block₄ block₅ block₆ blockL total layout scripted small digests injective injective₁
    injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL inside live lengths admitted
    (j := j) (by omega)
  have sent := sent30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    total injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL
    inside live lengths admitted
  have accepts := point30_search E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    injectiveL inside live lengths admitted
  have fits := fits30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    total injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL
    inside live lengths admitted
  have matrixed := matrixed30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    injectiveL inside live lengths admitted
  exact verifyOpen_accept_honest30 E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total layout shaped scripted terminalSetup expanded points values registered default
    injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL slots
    long live lengths stated admitted found fields small
    (summedBefore30_closed member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL terminalSetup responds worked pools slots injective injective₁ injective₂
      injective₃ injective₄ injective₅ injective₆ longP wired answered points values expanded
      statedAt.1 statedAt.2.1 statedAt.2.2 registered sent accepts fits matrixed)

end Honest

/-- The honest-prover theorem (H) for the two rows of `key30.aks`: `verifyOpen` accepts the bytes
of the model honest prover with the response nonce search (`verifyOpen_accept_honest30_summed`),
under the hypotheses of `VerifyCompleteSearch30`. -/
theorem key30_verify_complete_search : VerifyCompleteSearch30 := by
  intro E _ _ _ _ _ Coord _ _ _ r member pub zMax rice layout shaped scripted terminal expanded
    points values registered default block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL slots
    total long tables places live lengths stated admitted proof data found fields small
  obtain ⟨full, terminalSetup⟩ := terminal
  exact verifyOpen_accept_honest30_summed E member pub block block₁ block₂ block₃ block₄ block₅
    block₆ blockL total layout shaped scripted terminalSetup expanded points values registered
    default injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    injectiveL slots long live lengths stated admitted found fields small

end NightstreamFPrime.Spec.Compression.Akita.Replay
