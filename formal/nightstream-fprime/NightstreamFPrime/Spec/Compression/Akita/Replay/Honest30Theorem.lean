import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Closed
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30ProverPools

/-! Byte-level completeness of the byte verifier for the model honest prover with the response
nonce search on the table `codeTableB30` of a row of `key30.aks` (Akita revision `d50f700`,
`first_jointly_accepted_nonce`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.9 with
Lemma 10.7, (146), (150), (153) and (155)).

- `pointB30_length`: the transcript `pointB30` of a proof has `total` stages.
- `verifyOpen_accept_honest30`: under `Admitted30` on `codeTableB30`, the work event `PowFound30`,
  the field pools `PoolsField30` and a byte budget `zMax` below `2^32`, the bytes of `honest30`
  with the work nonces `workB30` and their response nonces fit the script, and `verifyOpen`
  accepts them. It is `verifyOpen_accept_of_wires30_closed` at the wire messages of `honest30`
  and the transcript `pointB30`, with the facts of the prover (`fit30_honest`,
  `responds30_honest`, `wired30_honest`, `answered30_honest`, `stated30_honest`,
  `sent30_honest`, `point30_search`, `fits30_honest`, `matrixed30_honest`, `worked30_honest`,
  `pools30_honest`). Named hypothesis: the plain rounds `SummedBefore30` on these bytes. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix)

open Replayer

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

omit [Nonempty Coord] in
/-- The transcript `pointB30` of a proof has `total` stages. -/
theorem pointB30_length (proof : ℕ → Key30.Wire r E) :
    (pointB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pub member total
      proof).rest.length = total :=
  Extract.final_length (.done proof) _

/-- Byte-level completeness of the byte verifier for the model honest prover `honest30` with the
response nonce search on the table `codeTableB30` of a row of `key30.aks`: for the statement of
`pub` with the tables `tables` and the points `places`, under the event `Admitted30` on
`codeTableB30`, the work event `PowFound30` (153), the field pools `PoolsField30` of the honest
run and a byte budget `zMax` below `2^32`, the bytes of `honest30` with the work nonces `workB30`
and their response nonces fit the script, and `verifyOpen` accepts them. Named hypothesis: the
plain rounds of the levels in the first-stop form `SummedBefore30` on these bytes. -/
theorem verifyOpen_accept_honest30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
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
    (fields : PoolsField30 pub (placedProof) (placedMsgs)) (small : zMax < 2 ^ 32)
    (summed : SummedBefore30 pub (placedProof) (placedMsgs) (proofOf)) :
    Encode.DataFit pub.ops (dataOf) ∧ verifyOpen pub (placedProof) = .verdict .accept := by
  have inside : 586 < total := by omega
  have digests := digests_sha3 default
  have statedAt := stated30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total stated (placedProof) (placedMsgs)
    (lastRows30 r (Extract.Page.data ((proofOf) 493)))
    (lastPartial30 r (Extract.Page.data ((proofOf) 586)))
  refine ⟨dataFit_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
    layout scripted small default injective injective₁ injective₂ injective₃ injective₄ injective₅
    injective₆ injectiveL inside live lengths admitted, ?_⟩
  exact verifyOpen_accept_of_wires30_closed member layout scripted
    (fit30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total layout
      scripted small digests injective injective₁ injective₂ injective₃ injective₄ injective₅
      injective₆ injectiveL inside live lengths admitted)
    block block₁ block₂ block₃ block₄ block₅ block₆ blockL (point := pointOf) shaped terminalSetup
    expanded points values
    (responds30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      layout scripted injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
      injectiveL inside live lengths admitted)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL
    (by rw [pointB30_length E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      total]; exact long)
    (fun j le => wired30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
      blockL total (by omega))
    (fun j lt => answered30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆
      blockL total layout scripted small digests injective injective₁ injective₂ injective₃
      injective₄ injective₅ injective₆ injectiveL inside live lengths admitted (by omega))
    statedAt.1 statedAt.2.1 statedAt.2.2 registered
    (sent30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL inside
      live lengths admitted)
    summed
    (point30_search E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL inside
      live lengths admitted)
    (fits30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL inside
      live lengths admitted)
    (matrixed30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL inside
      live lengths admitted)
    (worked30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      layout scripted small digests injective injective₁ injective₂ injective₃ injective₄
      injective₅ injective₆ injectiveL inside live lengths admitted found)
    (pools30_honest E member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      layout scripted small digests injective injective₁ injective₂ injective₃ injective₄
      injective₅ injective₆ injectiveL inside live lengths admitted fields)

end Honest

end NightstreamFPrime.Spec.Compression.Akita.Replay
