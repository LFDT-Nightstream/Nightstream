import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Honest
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Quiet

/-! A first stop at the terminal of the replay of the bytes of given wire messages of a row of
`key30.aks` is impossible (Akita revision `d50f700`, `fold/terminal.rs`; ePrint 2026/1983,
revision of 2026-11-23, Section 8.2 with (127) to (131)).

- `digestFits30`: the closed check of the digests of the last blocks of `t` and `e` (1573 in the
  stage 493 and 1872 in the stage 586), with no write of their keys before the terminal 1877.
- `bytesBack30`, `zBytes30`: after a run with no stop before the terminal, the bytes of a digest
  and of the payload of `z` on the state before the terminal are the bytes of `bytesOf30`.
- `digests30_bytes`, `payload30_bytes`, `response30_before`: then `Digests30` holds for the last
  blocks `lastRows30` and `lastPartial30` of the wire messages 493 and 586, `Payload30` holds and
  the response of `note30` is the one of the wire message 587, when `Golomb.Fits` holds for it.
  The run before the terminal covers the read of `z` (1876), so no condition after it is needed.
- `last30_of_reads`: `last30_of_passed` with its readings as hypotheses. `SummedBefore30`: the plain
  rounds `Summed30` at each stage with no stop before its `limitAt`.
- `terminal30_passes`: on a transcript that `Key30.Tower.accepts` accepts, whose wire messages are
  `wires` and whose answers are `reply30` on the replay, the step of the terminal passes after a
  run with no stop before it (`StepsPass30 … [1877]`). The readings are `reads30Upto_bytes` at the
  stage 586: each level is complete there. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

/-- The operation `c` of `ops` is the digest of `key`. -/
def digestAt (ops : List Op) (c : ℕ) (key : Key) : Bool :=
  match ops[c]? with
  | some (Op.digest k) => decide (k = key)
  | _ => false

theorem digestAt_sound {ops : List Op} {c : ℕ} {key : Key} (at_ : digestAt ops c key = true) :
    ops[c]? = some (.digest key) := by
  unfold digestAt at at_
  split at at_
  next k found =>
    rw [of_decide_eq_true at_] at found
    exact found
  next => cases at_

/-- The digests of the last blocks of `t` and `e` of the skeleton of `layout30 r`: at 1573 in the
stage 493 and at 1872 in the stage 586, and no operation after them before the terminal 1877
writes their keys. -/
def digestFits30 (r : Key30.Row) : Prop :=
  digestAt (skeleton (layout30 r 0 0)) 1573 ⟨6, "terminal_t_last_block_digest", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) 1573 = 493 ∧
    frees (((sk30 r).take 1877).drop 1574) [⟨6, "terminal_t_last_block_digest", none⟩] [] = true ∧
    digestAt (skeleton (layout30 r 0 0)) 1872 ⟨7, "terminal.e_last_block_digest", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) 1872 = 586 ∧
    frees (((sk30 r).take 1877).drop 1873) [⟨7, "terminal.e_last_block_digest", none⟩] [] = true

theorem digestFits30_w26 : digestFits30 Key30.w26 := by
  unfold digestFits30
  decide +kernel

theorem digestFits30_w27 : digestFits30 Key30.w27 := by
  unfold digestFits30
  decide +kernel

theorem digestFits30_of {r : Key30.Row} (member : r ∈ Key30.rows) : digestFits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact digestFits30_w26
  · exact digestFits30_w27

theorem erase_digest {op : Op} {key : Key} (same : op.erase = .digest key) : op = .digest key := by
  cases op <;> first | (cases same; rfl) | cases same

section Bytes

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "ranLast" =>
  Prod.fst (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1877)
    (channelStart pub)) = Except.ok ()

variable (member : r ∈ Key30.rows) {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops) (fit : Fit30 r pub wires work respond)
include member layout scripted fit

/-- On the bytes `bytesOf30`, after a run with no stop before the terminal 1877, the bytes of the
key of a digest at `c` that no operation from `c + 1` to 1877 writes are, on the state before the
terminal, the digest `digest30` of the wire message of its stage. -/
theorem bytesBack30 {c : ℕ} {key : Key}
    (found : (skeleton (layout30 r 0 0))[c]? = some (.digest key)) (before : c + 1 ≤ 1877)
    (free : frees (((sk30 r).take 1877).drop (c + 1)) [key] [] = true) (ran : ranLast) :
    bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1)) key =
      digest30 r pub (wires (stageAt pub.ops.toList c)).data key := by
  have erased := erased30 layout scripted
  have size : pub.ops.size - 1 = 1877 := by
    rw [size_skeleton erased, skeleton30_length member]
  have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.digest key) := by
    rw [erased]
    exact found
  rw [List.getElem?_map, Array.getElem?_toList] at mapped
  obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
  obtain rfl : op = .digest key := erase_digest erasedOp
  have ran' := runFrom_take_ok pub _ _ _ (c + 1) _ ran
  rw [List.take_take, Nat.min_eq_left before] at ran'
  have cored := congrArg Core.bytes (core_bytesOf30 fit at_ rfl ran')
  have entry := congrFun cored key
  simp only [core, store, datum30, Function.update_self] at entry
  have kept := stateBefore_held pub placedProof placedMsgs pub.ops before
    (frees_writes (joined_frees erased 1877 (c + 1) [key] [] free) List.mem_cons_self)
  rw [size, bytesIn, kept.2.2.2, entry, Option.getD_some]

/-- On the bytes `bytesOf30`, after a run with no stop before the terminal 1877, the payload of
`z` on the state before the terminal is the Golomb code of the response of the wire message 587. -/
theorem zBytes30 (ran : ranLast) :
    bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
        ⟨7, "terminal.z", none⟩ =
      Golomb.encode pub.layout.terminal.params (zOf30 r (wires 587).data) := by
  have erased := erased30 layout scripted
  have size : pub.ops.size - 1 = 1876 + 1 := by
    rw [size_skeleton erased, skeleton30_length member]
  have checked := zFits30_of member
  unfold zFits30 at checked
  split at checked
  next key most found =>
    rw [Bool.and_eq_true] at checked
    obtain ⟨same, staged⟩ := checked
    rw [of_decide_eq_true same] at found
    have mapped : (pub.ops.toList.map Op.erase)[1876]? =
        some (.bounded ⟨7, "terminal.z", none⟩ most) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain ⟨most', rfl⟩ := erase_bounded erasedOp
    have stage : stageAt pub.ops.toList 1876 = 587 := by
      rw [← stageAt_erase, erased]
      exact of_decide_eq_true staged
    have stored := bounded_bytesOf30 fit at_ ran
    rw [stage] at stored
    rw [size, bytesIn, stored, Option.getD_some]
  next => cases checked

/-- On the bytes `bytesOf30`, after a run with no stop before the terminal 1877, the digests of
the state before the terminal are those of the last blocks `lastRows30` of the wire message 493
and `lastPartial30` of the wire message 586. -/
theorem digests30_bytes (ran : ranLast) :
    Digests30 pub placedProof placedMsgs (lastRows30 r (wires 493).data)
      (lastPartial30 r (wires 586).data) := by
  have erased := erased30 layout scripted
  obtain ⟨tAt, tStage, tFree, eAt, eStage, eFree⟩ := digestFits30_of member
  have tStage' : stageAt pub.ops.toList 1573 = 493 := by
    rw [← stageAt_erase, erased]
    exact tStage
  have eStage' : stageAt pub.ops.toList 1872 = 586 := by
    rw [← stageAt_erase, erased]
    exact eStage
  have tBack := bytesBack30 member layout scripted fit (digestAt_sound tAt) (by decide) tFree ran
  have eBack := bytesBack30 member layout scripted fit (digestAt_sound eAt) (by decide) eFree ran
  rw [tStage'] at tBack
  rw [eStage'] at eBack
  refine ⟨?_, ?_⟩
  · show _ = bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
      ⟨7, "terminal.e_last_block_digest", none⟩
    rw [eBack]
    rfl
  · show _ = bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
      ⟨6, "terminal_t_last_block_digest", none⟩
    rw [tBack]
    rfl

/-- On the bytes `bytesOf30`, after a run with no stop before the terminal 1877, the payload of `z`
decodes when `Golomb.Fits` holds for the response of the wire message 587. -/
theorem payload30_bytes (ran : ranLast)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true) :
    Payload30 pub placedProof placedMsgs := by
  unfold Payload30
  show Golomb.decode pub.layout.terminal.params
    (bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
      ⟨7, "terminal.z", none⟩) ≠ none
  rw [zBytes30 member layout scripted fit ran, Golomb.decode_encode fits]
  simp

/-- The form of `response30_back` after a run with no stop before the terminal 1877: the response
of `note30` is the one of the wire message 587, when `Golomb.Fits` holds for it. -/
theorem response30_before (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (ran : ranLast)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).response =
      (wires 587).data.response := by
  show zSource Key30.terminal ((Golomb.decode pub.layout.terminal.params
    (bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
      ⟨7, "terminal.z", none⟩)).getD #[]) = _
  rw [zBytes30 member layout scripted fit ran, Golomb.decode_encode fits, Option.getD_some,
    zSource_zOf30]

end Bytes

section Last

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

omit [Fintype Coord] [DecidableEq Coord] in
/-- `last30_of_passed` with its readings as hypotheses: the fold answer of the terminal, the
statement and the partials of the wire message 586, and the response of the wire message 587. -/
theorem last30_of_reads (digests : Digests30 pub proof messages tLast eLast)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (terminal : ∃ reply, point.reply o.terminal.start = some reply ∧
      ∀ i, o.terminal.decode (reply (some (o.terminal.block i))) =
        some (challenge30L pub proof messages i))
    (statement : (point.wire 586).data.statement =
      (note30 (E := E) r pub proof messages tLast eLast).statement)
    (partials : (point.wire 586).data.partials =
      (note30 (E := E) r pub proof messages tLast eLast).partials)
    (response : (point.wire 587).data.response =
      (note30 (E := E) r pub proof messages tLast eLast).response)
    (passed : o.terminal.Passed point) : Last30 (E := E) pub proof messages tLast eLast := by
  obtain ⟨reply, answered, decodedAt⟩ := terminal
  subst tower
  have challenged := (Extract.Terminal.fold_of_reply _ answered decodedAt).1
  obtain ⟨-, accepts, short, -⟩ := passed
  have response : ∀ k, k = 587 → (point.wire k).data.response =
      (note30 (E := E) r pub proof messages tLast eLast).response := fun k at_ => by
    subst at_
    exact response
  refine ⟨digests.1, digests.2, ?_, ?_⟩
  · have short' : Extract.Route.Short _ _ ((point.wire (586 + 1)).data.response) := short
    rw [response] at short'
    · exact short'
    · rfl
  · rw [challenged] at accepts
    have accepts' : ({ ((point.take 586).wire 586).data.statement with
        matrix := matrixOf Key30.terminal (full30 pub) }).Accepts
      ((point.take 586).wire 586).data.partials (challenge30L pub proof messages)
      ((point.wire (586 + 1)).data.response) := accepts
    rw [Prefix.wire_take le_rfl, statement, partials, response] at accepts'
    · exact accepts'
    · rfl

end Last

/-- `Summed30` in the first-stop form: at each stage `k` with no stop before `limitAt k`, the
plain rounds of the levels up to `k` have `Summed30`. -/
def SummedBefore30 {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (pub : Public)
    (proof : ByteArray) (messages : Array Message) (wires : ℕ → Key30.Wire r E) : Prop :=
  ∀ k, (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
    (channelStart pub)).1 = .ok () → Summed30 pub proof messages wires k

section Terminal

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

/-- A first stop at the terminal is impossible: on the bytes `bytesOf30` of the wire messages
`wires` and a transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire messages up to
587 are `wires` and whose answers before 587 are `reply30` on the replay, the step of the terminal
1877 passes after a run with no stop before it. The readings are `reads30Upto_bytes` at the stage
586, where each level is complete. Named hypotheses: those of `reads30Upto_bytes` (the statement of
the public input at the wire message 0, `Registered30`, `Sent30`, the plain rounds `Summed30`,
`Golomb.Fits` of the response of the wire message 587 and the matrix `matrixed`); the plain rounds
in the first-stop form `SummedBefore30`. -/
theorem terminal30_passes {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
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
    StepsPass30 pub placedProof placedMsgs [1877] := by
  intro i inside before
  obtain rfl : i = 1877 := List.mem_singleton.mp inside
  have erased := erased30 layout scripted
  have size : pub.ops.size - 1 = 1877 := by
    rw [size_skeleton erased, skeleton30_length member]
  have bits := (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  have ran : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList 586)) (channelStart pub)) =
      Except.ok () := by
    have cut := runFrom_take_ok pub _ _ _ (limitAt pub.ops.toList 586) _ before
    rwa [List.take_take, Nat.min_eq_left (size ▸ limitAt30_last member erased bits)] at cut
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 586) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran points values expanded committed valued placed
    registered sent (summed 586 ran) accepts rfl rfl fits matrixed
  have terminal : ∃ reply, point.reply (tower).terminal.start = some reply ∧
      ∀ i, (tower).terminal.decode (reply (some ((tower).terminal.block i))) =
        some (challenge30L pub placedProof placedMsgs i) :=
    reads30_foldL member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      injectiveL (answered 586 (by decide)) ran
  obtain ⟨-, -, -, -, -, -, -, -, -, passed⟩ := accepts
  have last := last30_of_reads (tower) pub placedProof placedMsgs (lastRows30 r (wires 493).data)
    (lastPartial30 r (wires 586).data) (digests30_bytes member layout scripted fit before) rfl
    terminal (reads.statement le_rfl) (reads.partials le_rfl)
    (by
      rw [wired 587 le_rfl]
      exact (response30_before member layout scripted fit _ _ before fits).symm)
    passed
  have before' : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (pub.ops.size - 1)) (channelStart pub)).1 = .ok () := by
    rw [size]
    exact before
  obtain ⟨out, accepted⟩ := terminal30_of_last pub placedProof placedMsgs
    (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data) member layout scripted
    terminalSetup (decode_aligned (decode_encode_place (dataFit_bytesOf30 fit)))
    (payload30_bytes member layout scripted fit before fits) last before'
  intro op at_
  have terminalAt := (script30 member (layout ▸ scripted)).2.1
  rw [size, at_] at terminalAt
  cases terminalAt
  rw [step_terminal]
  have valued : terminalValue pub (stateBefore pub placedProof placedMsgs pub.ops 1877) 7 =
      some (.ok out) := by
    unfold terminalValue
    dsimp only
    rw [terminalSetup, Option.map_some, ← size]
    exact congrArg some accepted
  rw [valued]
  rfl

end Terminal

end NightstreamFPrime.Spec.Compression.Akita.Replay
