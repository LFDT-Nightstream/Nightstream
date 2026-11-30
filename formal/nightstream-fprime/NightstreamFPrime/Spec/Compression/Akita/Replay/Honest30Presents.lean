import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Sends
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Bundle

/-! The prefix form of `Presents30` on the bytes of given wire messages of a row of `key30.aks`
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 9 with (136) and
Section 10.3).

- `presents30Upto_bytes`: for the bytes `bytesOf30` of the wire messages `wires` and a transcript
  of `tower30` whose wire messages up to the stage `k` are `wires` and whose answers up to `k`
  are `reply30` on the replay, with no stop before `limitAt k`, `Presents30Upto k` holds from the
  readings `Reads30Upto k`, the response nonces and the work slots, the plain rounds `Summed30`,
  and the `follows` of the level in progress. The messages of the paths of the levels (`sentℓ` of
  `presentsAt30Upto_of`) are `sent30`, and the messages of the bytes are aligned with the reading
  operations (`decode_encode_place`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Presents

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
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "zeroth" =>
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars (And.left (Key30.root_sized r member)) 8
    Key30.quotientDigits₀ (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
    (Key30.rootDecode E r) Extract.Page.read Key30.mass (0 + 1) Key30.setupVars
    (Key30.Tower.flat tower) (Key30.Tower.scan (tower30_shared member pub))

local notation "first" =>
  Tier.pinned (Extract.liftBatch (Key30.Tower.β₁ tower) (Key30.Tower.key₁ tower)
    (Key30.Tower.openKey₁ tower) (Key30.Tower.claim₁ tower) Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) (Key30.Tower.block₁ tower)
    (Key30.decode₁ E r) Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 (Key30.Tower.registry tower) (Key30.Tower.flat tower))
    (fun ω _ => Batch.pinBreak (Key30.Tower.key₁ tower) (Key30.Tower.openKey₁ tower) _ 0
      (Key30.Tower.reference tower) ω)

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "second" =>
  Extract.liftFold (Key30.Tower.β₂ tower) (Key30.Tower.key₂ tower) (Key30.Tower.openKey₂ tower)
    (Key30.Tower.claim₂ tower) (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) (Key30.Tower.block₂ tower)
    code₂ Extract.Page.read 51 (Tier.finish (first))

local notation "third" =>
  Tier.tensored (Extract.liftFold (Key30.Tower.β₃ tower) (Key30.Tower.key₃ tower)
    (Key30.Tower.openKey₃ tower) (Key30.Tower.claim₃ tower)
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) (Key30.Tower.block₃ tower)
    code₃ Extract.Page.read 51 (Tier.finish (second))) (Common.Level.tail (Key30.level₃ r))

local notation "fourth" =>
  Tier.tensored (Extract.committedTrace (fold := Key30.level₄.fold) (Key30.Tower.key₄ tower)
    (Key30.Tower.openKey₄ tower) (Key30.Tower.claim₄ tower)
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) (Key30.Tower.block₄ tower) code₄ Extract.Page.read 31
    (Tier.finish (third))) Key30.level₄.tail

local notation "fifth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₅.fold) (Key30.Tower.key₅ tower)
    (Key30.Tower.openKey₅ tower) (Key30.Tower.claim₅ tower)
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..))))
    (Key30.Tower.block₅ tower) code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish (fourth))) Key30.level₅.tail

local notation "sixth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₆.fold) (Key30.Tower.key₆ tower)
    (Key30.Tower.openKey₆ tower) (Key30.Tower.claim₆ tower)
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    (Key30.Tower.block₆ tower) code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish (fifth))) Key30.level₆.tail

local notation "pathEnd" ℓ =>
  pathAt30 E pub (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) r ℓ

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include member layout scripted fit

/-- `Presents30Upto k` on the bytes `bytesOf30` of the wire messages `wires`, for a transcript of
`tower30` whose wire messages up to the stage `k ≥ 1` are `wires` and whose answers of the stages
up to `k` are `reply30` on the replay, with no stop before `limitAt k`. Named hypotheses: the
readings `reads`, the response nonces `nonce`, the work slots `work`, the plain sum-check rounds
`summed` of the levels (`Summed30`: the round polynomial of each wire message has `p(0) + p(1)`
of the claim of the round of the code), and `followsℓ` for the level in progress. `points`,
`values`, `expanded`: the shape of the public statement and the setup prefixes. -/
theorem presents30Upto_bytes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (long : 587 ≤ point.rest.length) {k : ℕ} (early : 1 ≤ k) (inside : k ≤ 587)
    (wired : ∀ j ≤ k, point.wire j = wires j)
    (answered : ∀ j ≤ k, j < 587 → point.reply j = some (replyAt j)) (ran : ranTo k)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (reads : Reads30Upto pub placedProof placedMsgs tLast eLast k fun j => (point.wire j).data)
    (nonce : ∀ j < 8, starts30.getD j 0 ≤ k →
      (((point.wire (starts30.getD j 0)).nonce : ℕ) < Extract.responseTries ↔
        StepOk pub placedProof placedMsgs ((nonceIndices30 r).getD j 0)))
    (work : ∀ j ≤ k, j < 587 → ∀ reply, point.reply j = some reply →
      (reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD j 0) ↔
        StepOk pub placedProof placedMsgs ((workIndices30 r).getD j 0)))
    (summed : Summed30 pub placedProof placedMsgs wires k)
    (follows₀ : 2 ≤ k → k < 86 → Extract.Follows ((zeroth).check (point.wire 1)
      (challenge30₀ r pub placedProof placedMsgs) 0) (pathEnd 0) (k - 2))
    (follows₁ : 88 ≤ k → k < 166 → Extract.Follows ((first).check (point.wire 87)
      (challenge30₁ r pub placedProof placedMsgs) 0) (pathEnd 1) (k - 88))
    (follows₂ : 167 ≤ k → k < 236 → Extract.Follows ((second).check (point.wire 166)
      (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0) (pathEnd 2) (k - 167))
    (follows₃ : 237 ≤ k → k < 319 → Extract.Follows ((third).check (point.wire 236)
      (challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r)) 0) (pathEnd 3) (k - 237))
    (follows₄ : 320 ≤ k → k < 398 → Extract.Follows ((fourth).check (point.wire 319)
      (challengeTrace pub placedProof placedMsgs 4 Key30.level₄) 0) (pathEnd 4) (k - 320))
    (follows₅ : 399 ≤ k → k < 492 → Extract.Follows ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0) (pathEnd 5) (k - 399))
    (follows₆ : 493 ≤ k → k < 586 → Extract.Follows ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0) (pathEnd 6) (k - 493)) :
    Presents30Upto member pub placedProof placedMsgs tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL k point :=
  presentsAt30Upto_of member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL tower (tower30_shared member pub) rfl slots injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL long early inside answered ran
    (decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))) points values expanded reads
    nonce work
    (fun started => sent30 member layout scripted fit ran wired 0 (summed 0 started) started)
    (fun started => sent30 member layout scripted fit ran wired 1 (summed 1 started) started)
    (fun started => sent30 member layout scripted fit ran wired 2 (summed 2 started) started)
    (fun started => sent30 member layout scripted fit ran wired 3 (summed 3 started) started)
    (fun started => sent30 member layout scripted fit ran wired 4 (summed 4 started) started)
    (fun started => sent30 member layout scripted fit ran wired 5 (summed 5 started) started)
    (fun started => sent30 member layout scripted fit ran wired 6 (summed 6 started) started)
    follows₀ follows₁ follows₂ follows₃ follows₄ follows₅ follows₆

end Presents

end NightstreamFPrime.Spec.Compression.Akita.Replay
