import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Traced
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Presents

/-! The readings `Reads30Upto` and the prefix form of `Presents30` on the bytes of given wire
messages of a row of `key30.aks`, from the links of `Key30.Tower.accepts` (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 5.4 with (72), Section 8.2,
Section 9 with (136) and Section 10.3).

- `claim_eq`: two claims of a level with one group are equal when their payloads, opening
  payloads, points and values are equal. `note30_matrix`: the statement of the terminal of
  `note30` has the matrix of the setup (the guard of `matrixed`).
- `reads30_claim₁`: the claim of level 1 at the wire message 87 is the claim of `note30` (the
  second link `RootLinked`, the weights of the stage 86, `Sent30` and the read-back of the opening
  payload at the stage 86).
- `reads30Upto_bytes`: for the bytes `bytesOf30` of the wire messages `wires` and a transcript
  of `tower30` that `Key30.Tower.accepts` accepts, whose wire messages up to `k` are `wires` and
  whose answers up to `k` are `reply30` on the replay, with no stop before `limitAt k`, the
  readings `Reads30Upto k` hold. Each level whose next fold stage is at most `k` is shown by its
  late form, and the result of its game on the path of the code gives the claim of the next level.
- `presents30Upto_honest`: `presents30Upto_bytes` with these readings, for the last blocks
  `lastRows30` and `lastPartial30` of the wire messages 493 and 586. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

/-- Two claims of a level with one group are equal when their payloads, opening payloads, points
and values are equal. -/
theorem claim_eq {S : Shape} {O : OpeningShape S} {E : Type} {c c' : Extract.Claim O E}
    (payload : c.payload = c'.payload) (opened : c.openPayload = c'.openPayload)
    (pointed : c.point = c'.point) (valued : c.value = c'.value) : c = c' := by
  obtain ⟨a, b, p, v⟩ := c
  obtain ⟨a', b', p', v'⟩ := c'
  simp only at payload opened pointed valued
  subst payload opened pointed valued
  rfl

/-- The guard of the hypothesis `matrixed` of `reads30Upto_bytes`: the statement of the terminal
of `note30` has the matrix of the setup of the terminal. -/
theorem note30_matrix {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row)
    (pub : Public) (proof : ByteArray) (messages : Array Message)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree) :
    (note30 (E := E) r pub proof messages tLast eLast).statement.matrix =
      matrixOf Key30.terminal (full30 pub) :=
  rfl

section Honest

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

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs tLast eLast

include member layout scripted fit

/-- On a transcript that `Key30.Tower.accepts` accepts, whose wire messages 86 and 87 are those
of the bytes, with `Sent30`, the claim of level 1 at the wire message 87 is the claim of level 1 of
`note30`, when the commitments, values and points of the wire message 86 are those of `note30`,
the answer of the stage 86 is `reply30 86` on the replay and the run has no stop before
`limitAt 86`: the payload is the commitments of the wire message 86, the opening payload is the
one of the stage 86, the weights are the weights of the replay, the target is `Σ_g ϑ_g·v_g` and
the point has the segments of the points of the wire message 86 (the second link `RootLinked`). -/
theorem reads30_claim₁ (slots : 2 ≤ Fintype.card Coord)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (wired₈₇ : point.wire 87 = wires 87) (sent : Sent30 wires)
    (commits : (point.wire 86).data.commits = (noteOf).commits)
    (valued : (point.wire 86).data.values = (noteOf).values)
    (placed : (point.wire 86).data.points = (noteOf).points)
    (listed : ∀ g : Fin 2, List.ofFn ((noteOf).points g) =
      (offPointIn (fused30 pub placedProof placedMsgs 0) g).map Ext.into)
    (answered : point.reply 86 = some (replyAt 86)) (ran : ranTo 86) :
    (point.wire 87).data.claim₁ = (noteOf).claim₁ := by
  have weighed := reads30_weights₁ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots answered ran
    (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 86
      Extract.Page.read (Key30.Note.values ∘ Extract.Page.data)
      (Key30.Note.places ∘ Extract.Page.data)) rfl
  have opened : (point.wire 87).data.claim₁.openPayload = (noteOf).claim₁.openPayload := by
    rw [wired₈₇]
    exact sent.level₁.trans (openPayload30₁_back member layout scripted fit tLast eLast ran).symm
  exact reads30_offClaim member block block₁ block₂ block₃ block₄ block₅ block₆ blockL tLast eLast
    accepts weighed commits valued placed listed opened

/-- The readings `Reads30Upto k` on the bytes `bytesOf30` of the wire messages `wires`, for a
transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire messages up to the stage
`k` are `wires` and whose answers of the stages up to `k` are `reply30` on the replay, with no stop
before `limitAt k`. Named hypotheses: the statement of the public input at the wire message 0
(`committed`, `valued`, `placed`), `Registered30`, `Sent30`, the plain sum-check rounds `summed`
(`Summed30`), the last blocks `tLast` and `eLast` of the wire messages 493 and 586, the byte
budget of `z` of the wire message 587 (`Golomb.Fits`), and the matrix of the statement of the
wire message 586 (`matrixed`; the link `Terminal.Linked` does not read it). `points`, `values`,
`expanded`: the shape of the public statement and the setup prefixes. -/
theorem reads30Upto_bytes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) {k : ℕ} (inside : k ≤ 587)
    (wired : ∀ j ≤ k, point.wire j = wires j)
    (answered : ∀ j ≤ k, j < 587 → point.reply j = some (replyAt j)) (ran : ranTo k)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : Summed30 pub placedProof placedMsgs wires k)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (last : tLast = lastRows30 r (wires 493).data)
    (final : eLast = lastPartial30 r (wires 586).data)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    Reads30Upto pub placedProof placedMsgs tLast eLast k fun j => (point.wire j).data := by
  by_cases early : k < 86
  · exact reads30Upto_early member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL tLast eLast (by omega) accepts early wired sent committed valued placed points
      (answered 0 (Nat.zero_le k) (by decide)) ran
  have late : 86 ≤ k := by omega
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have before : ∀ j < k, point.reply j = some (replyAt j) := fun j below =>
    answered j below.le (by omega)
  have ranAt : ∀ j ≤ k, ranTo j := fun j le => ranTo_mono pub _ _ le ran
  obtain ⟨-, costs₀, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  obtain ⟨⟨-, costs₁, -⟩, ⟨-, costs₂, -⟩, ⟨-, costs₃, -⟩, ⟨-, costs₄, -⟩, ⟨-, costs₅, -⟩,
    ⟨-, costs₆, -⟩⟩ := numbers30 (tower) (tower30_shared member pub)
  have counted : ∀ ℓ : Fin 7, Extract.countDraws (pathEnd ℓ) =
      [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 := fun ℓ =>
    countDraws_pathAt30 E pub member _ ℓ
  have claim₀ : (point.wire 1).data.claim = (noteOf).claim := by
    rw [wired 1 (by omega)]
    exact reads30_claim member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL tLast eLast (by omega) accepts (wired 0 (by omega)) (wired 1 (by omega)) sent
      committed valued placed points (answered 0 (by omega) (by decide)) (ranAt 0 (by omega))
  have commit₁ : 2 ≤ k → (point.wire 2).data.commit₁ = (noteOf).commit₁ := fun two => by
    rw [wired 2 two]
    exact (commit30₁_back member layout scripted fit tLast eLast (ranAt 2 two)).symm
  have shows₀ : Tier.Shows (zeroth) (challenge30₀ r pub placedProof placedMsgs) (pathEnd 0) 0
      point :=
    (showsUpto30₀_late member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots injective long late inside before ran aligned points values (expanded 0) claim₀
      (sent30 member layout scripted fit ran wired 0 (summed 0 (show 2 ≤ k by omega))
        (show 2 ≤ k by omega))).shows
      (by rw [counted 0]; show 84 ≤ k - 2; omega) (by rw [costs₀]; omega)
  obtain ⟨values₈₆, points₈₆, listed⟩ := reads30_offloaded member layout scripted block block₁
    block₂ block₃ block₄ block₅ block₆ blockL tLast eLast aligned points values (expanded 0) claim₀
    (fusedTo_of_work member layout scripted (by decide) late (fused30_works member).1 ran)
    accepts shows₀
  have commits₈₆ : (point.wire 86).data.commits = (noteOf).commits := by
    rw [wired 86 late]
    exact reads30_commits member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL tLast eLast accepts (wired 2 (by omega)) (wired 86 late) registered
      (ranAt 2 (by omega))
  have claim₁ : 87 ≤ k → (point.wire 87).data.claim₁ = (noteOf).claim₁ := fun at87 =>
    reads30_claim₁ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL tLast eLast (by omega) accepts (wired 87 at87) sent commits₈₆ values₈₆ points₈₆
      listed (answered 86 late (by decide)) (ranAt 86 late)
  have commit₂ : 88 ≤ k → (point.wire 88).data.commit₂ = (noteOf).commit₂ := fun l => by
    rw [wired 88 l]
    exact (commit30₂_back member layout scripted fit tLast eLast (ranAt 88 l)).symm
  have claim₂ : 166 ≤ k → (point.wire 166).data.claim₂ = (noteOf).claim₂ := by
    intro l
    have shows₁ : Tier.Shows (first) (challenge30₁ r pub placedProof placedMsgs) (pathEnd 1) 0
        point :=
      (showsUpto30₁_late member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots injective₁ long l inside before ran aligned (expanded 1) (claim₁ (by omega))
        (sent30 member layout scripted fit ran wired 1 (summed 1 (show 88 ≤ k by omega))
          (show 88 ≤ k by omega))).shows
        (by rw [counted 1]; show 78 ≤ k - 88; omega) (by rw [costs₁]; omega)
    obtain ⟨payloadEq, pointEq, valueEq⟩ := reads30_linked₁ member layout scripted block block₁
      block₂ block₃ block₄ block₅ block₆ blockL tLast eLast aligned (expanded 1) (claim₁ (by omega))
      (fusedTo_of_work member layout scripted (by decide) l (fused30_works member).2 ran) accepts
      shows₁
    refine claim_eq (payloadEq.trans (commit₂ (by omega))) ?_ pointEq valueEq
    rw [wired 166 l]
    exact (openPayload30₂_back member layout scripted fit tLast eLast (ranAt 166 l)).symm
  have commit₃ : 167 ≤ k → (point.wire 167).data.commit₃ = (noteOf).commit₃ := fun l => by
    rw [wired 167 l]
    exact (commit30₃_back member layout scripted fit tLast eLast (ranAt 167 l)).symm
  have claim₃ : 236 ≤ k → (point.wire 236).data.claim₃ = (noteOf).claim₃ := by
    intro l
    have fusedAt : fusedIndex pub.layout 2 = fusedIndex (layout30 r 0 0) 2 := by
      rw [layout, fusedIndex30]
    have fused₂ := through_of_work member layout scripted (c := fusedIndex (layout30 r 0 0) 2)
      (by decide) l (lateChecked30_of member).1 ran
    rw [← fusedAt] at fused₂
    have shows₂ := (showsUpto30₂_late member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (tower) (tower30_shared member pub) rfl slots injective₂ long l inside
      before ran aligned (expanded 2) (claim₂ (by omega))
      (sent30 member layout scripted fit ran wired 2 (summed 2 (show 167 ≤ k by omega))
        (show 167 ≤ k by omega))).shows
      (by rw [counted 2]; show 69 ≤ k - 167; omega) (by rw [costs₂]; omega)
    obtain ⟨payloadEq, pointEq, valueEq⟩ := reads30_linked₂ member layout scripted block block₁
      block₂ block₃ block₄ block₅ block₆ blockL (tower) (tower30_shared member pub) tLast eLast rfl
      aligned (expanded 2) (claim₂ (by omega)) fused₂ accepts shows₂
    refine claim_eq (payloadEq.trans (commit₃ (by omega))) ?_ pointEq valueEq
    rw [wired 236 l]
    exact (openPayload30₃_back member layout scripted fit tLast eLast (ranAt 236 l)).symm
  have commit₄ : 237 ≤ k → (point.wire 237).data.commit₄ = (noteOf).commit₄ := fun l => by
    rw [wired 237 l]
    exact (commit30₄_back member layout scripted fit tLast eLast (ranAt 237 l)).symm
  have claim₄ : 319 ≤ k → (point.wire 319).data.claim₄ = (noteOf).claim₄ := by
    intro l
    have shows₃ := (showsUpto30₃_late member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (tower) (tower30_shared member pub) rfl slots injective₃ long l inside
      before ran aligned (expanded 3) (claim₃ (by omega))
      (sent30 member layout scripted fit ran wired 3 (summed 3 (show 237 ≤ k by omega))
        (show 237 ≤ k by omega))).shows
      (by rw [counted 3]; show 82 ≤ k - 237; omega) (by rw [costs₃]; omega)
    refine reads30_traced₃ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) tLast eLast rfl aligned (expanded 3)
      (claim₃ (by omega))
      (through_of_work member layout scripted (by decide) l (lateChecked30_of member).2.1 ran)
      accepts shows₃ (commit₄ (by omega)) ?_
    rw [wired 319 l]
    exact (openPayload30₄_back member layout scripted fit tLast eLast (ranAt 319 l)).symm
  have commit₅ : 320 ≤ k → (point.wire 320).data.commit₅ = (noteOf).commit₅ := fun l => by
    rw [wired 320 l]
    exact (commit30₅_back member layout scripted fit tLast eLast (ranAt 320 l)).symm
  have claim₅ : 398 ≤ k → (point.wire 398).data.claim₅ = (noteOf).claim₅ := by
    intro l
    have shows₄ := (showsUpto30₄_late member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (tower) (tower30_shared member pub) rfl slots injective₄ long l inside
      before ran aligned (expanded 4) (claim₄ (by omega))
      (sent30 member layout scripted fit ran wired 4 (summed 4 (show 320 ≤ k by omega))
        (show 320 ≤ k by omega))).shows
      (by rw [counted 4]; show 78 ≤ k - 320; omega) (by rw [costs₄]; omega)
    refine reads30_traced₄ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) tLast eLast rfl aligned (expanded 4)
      (claim₄ (by omega))
      (through_of_work member layout scripted (by decide) l (lateChecked30_of member).2.2.1 ran)
      accepts shows₄ (commit₅ (by omega)) ?_
    rw [wired 398 l]
    exact (openPayload30₅_back member layout scripted fit tLast eLast (ranAt 398 l)).symm
  have commit₆ : 399 ≤ k → (point.wire 399).data.commit₆ = (noteOf).commit₆ := fun l => by
    rw [wired 399 l]
    exact (commit30₆_back member layout scripted fit tLast eLast (ranAt 399 l)).symm
  have claim₆ : 492 ≤ k → (point.wire 492).data.claim₆ = (noteOf).claim₆ := by
    intro l
    have shows₅ := (showsUpto30₅_late member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (tower) (tower30_shared member pub) rfl slots injective₅ long l inside
      before ran aligned (expanded 5) (claim₅ (by omega))
      (sent30 member layout scripted fit ran wired 5 (summed 5 (show 399 ≤ k by omega))
        (show 399 ≤ k by omega))).shows
      (by rw [counted 5]; show 93 ≤ k - 399; omega) (by rw [costs₅]; omega)
    refine reads30_traced₅ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) tLast eLast rfl aligned (expanded 5)
      (claim₅ (by omega))
      (through_of_work member layout scripted (by decide) l (lateChecked30_of member).2.2.2.1 ran)
      accepts shows₅ (commit₆ (by omega)) ?_
    rw [wired 492 l]
    exact (openPayload30₆_back member layout scripted fit tLast eLast (ranAt 492 l)).symm
  have state : 493 ≤ k → (point.wire 493).data.state = (noteOf).state := fun l => by
    rw [wired 493 l]
    exact (state30_back member layout scripted fit tLast eLast (ranAt 493 l) last).symm
  have statement : 586 ≤ k → (point.wire 586).data.statement = (noteOf).statement := by
    intro l
    have shows₆ := (showsUpto30₆_late member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL (tower) (tower30_shared member pub) rfl slots injective₆ long l inside
      before ran aligned (expanded 6) (claim₆ (by omega))
      (sent30 member layout scripted fit ran wired 6 (summed 6 (show 493 ≤ k by omega))
        (show 493 ≤ k by omega))).shows
      (by rw [counted 6]; show 93 ≤ k - 493; omega) (by rw [costs₆]; omega)
    refine reads30_terminal member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL (tower) (tower30_shared member pub) tLast eLast rfl aligned (expanded 6)
      (claim₆ (by omega))
      (through_of_work member layout scripted (by decide) l (lateChecked30_of member).2.2.2.2.1
        ran)
      accepts shows₆ (state (by omega)) ?_
    rw [wired 586 l]
    exact matrixed
  have partials : 586 ≤ k → (point.wire 586).data.partials = (noteOf).partials := fun l => by
    rw [wired 586 l]
    exact (partials30_back member layout scripted fit tLast eLast (ranAt 586 l) final).symm
  have response : 587 ≤ k → (point.wire 587).data.response = (noteOf).response := fun l => by
    rw [wired 587 l]
    exact (response30_back member layout scripted fit tLast eLast (ranAt 587 l) fits).symm
  have wire₀ := wired 0 (Nat.zero_le k)
  have commit₀ : (point.wire 0).data.commit = (noteOf).commit := by
    rw [wire₀]
    exact committed
  have value₀ : (point.wire 0).data.value = (noteOf).value := by
    rw [wire₀]
    exact valued
  have place₀ : (point.wire 0).data.point = (noteOf).point := by
    rw [wire₀]
    exact placed
  exact ⟨commit₀, value₀, place₀, fun _ => claim₀, commit₁, fun _ => commits₈₆,
    fun _ => values₈₆, fun _ => points₈₆, claim₁, commit₂, claim₂, commit₃, claim₃, commit₄,
    claim₄, commit₅, claim₅, commit₆, claim₆, state, statement, partials, response⟩

/-- `Presents30Upto k` on the bytes `bytesOf30` of the wire messages `wires`, with the last blocks
`lastRows30` and `lastPartial30` of the wire messages 493 and 586, for a transcript of `tower30`
that `Key30.Tower.accepts` accepts, whose wire messages up to the stage `k ≥ 1` are `wires` and
whose answers of the stages up to `k` are `reply30` on the replay, with no stop before `limitAt k`.
Named hypotheses: the statement of the public input at the wire message 0 (`committed`,
`valued`, `placed`), `Registered30`, `Sent30`, the plain sum-check rounds `summed` (`Summed30`),
the byte budget of `z` of the wire message 587 (`Golomb.Fits`), the matrix of the statement of the
wire message 586 (`matrixed`), the response nonces `nonce` and the work slots `work`, and
`followsℓ` for the level in progress. `Fit30` is the section hypothesis `fit`. `points`, `values`,
`expanded`: the shape of the public statement and the setup prefixes. -/
theorem presents30Upto_honest (slots : 28 ≤ Fintype.card Coord)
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
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : Summed30 pub placedProof placedMsgs wires k)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub))
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (nonce : ∀ j < 8, starts30.getD j 0 ≤ k →
      (((point.wire (starts30.getD j 0)).nonce : ℕ) < Extract.responseTries ↔
        StepOk pub placedProof placedMsgs ((nonceIndices30 r).getD j 0)))
    (work : ∀ j ≤ k, j < 587 → ∀ reply, point.reply j = some reply →
      (reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD j 0) ↔
        StepOk pub placedProof placedMsgs ((workIndices30 r).getD j 0)))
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
    Presents30Upto member pub placedProof placedMsgs (lastRows30 r (wires 493).data)
      (lastPartial30 r (wires 586).data) block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
      point :=
  presents30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL _ _ slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
    injectiveL long early inside wired answered ran points values expanded
    (reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
      blockL _ _ slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆
      long inside wired answered ran points values expanded committed valued placed registered sent
      summed accepts rfl rfl fits matrixed)
    nonce work summed follows₀ follows₁ follows₂ follows₃ follows₄ follows₅ follows₆

end Honest

end NightstreamFPrime.Spec.Compression.Akita.Replay
