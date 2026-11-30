import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Works

/-! Theorem B of the join, direction "←", at the terminal of a row of `key30.aks` (Akita revision
`d50f700`, `fold/terminal.rs`, `VerifierFoldDraw`; ePrint 2026/1983, revision of 2026-11-23,
Section 8.2 with (127) to (131); `step_terminal_accepts` of `Replay/TerminalJoin.lean`).

- `Payload30`: the payload of `z` of the terminal decodes. The model has no payload, so it is a
  conjunct of theorem B "←". `payload30_guard`: an accepted proof has it.
- `Digests30`: the digests of the proof are those of the last blocks `tLast` and `eLast`.
  `Last30.digests`, `digests30_of_accept`.
- `drawn30_before`: after a run without a stop before the terminal, the fold challenges of the
  terminal group are the challenges of the sampler of the code on a message.
- `last30_of_passed`: on a transcript that presents the bytes, with `Digests30`, the checks
  `Terminal.Passed` of the model give `Last30`.
- `terminal30_of_last`: after a run without a stop before the terminal, with `Payload30` and
  `Last30`, `terminalRun` of the code accepts. The fold challenges are valid and the last one is a
  unit because the sampler of the code drew them (`foldChallenges_valid`, `isUnit_drawn`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- The payload of `z` of the terminal on the state before the terminal decodes. -/
def Payload30 (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop :=
  Golomb.decode pub.layout.terminal.params
    (terminalMessagesIn (terminalState30 pub proof messages) 7).payload ≠ none

/-- An accepted proof of `layout30 r` has `Payload30`. -/
theorem payload30_guard {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public}
    {proof : ByteArray} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest)) :
    Payload30 pub proof messages := by
  have found := payload30_of_accept member layout accepted terminalSetup decoded
  unfold Payload30
  rw [layout, found]
  simp

/-- The digests of the terminal of the proof are those of the last blocks `tLast` of `t` and
`eLast` of `e`. -/
def Digests30 (pub : Public) (proof : ByteArray) (messages : Array Message)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree) : Prop :=
  ringDigest pub.digest eLast =
      (terminalMessagesIn (terminalState30 pub proof messages) 7).eDigest ∧
    rowsDigestOf Key30.terminal pub.digest tLast =
      (terminalMessagesIn (terminalState30 pub proof messages) 7).tDigest

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [Fintype E] [DecidableEq E] in
/-- `Last30` has `Digests30`. -/
theorem Last30.digests {pub : Public} {proof : ByteArray} {messages : Array Message}
    {tLast : ℕ → Rq Key30.terminal.innerDegree} {eLast : Rq Key30.terminal.innerDegree}
    (last : Last30 (E := E) pub proof messages tLast eLast) :
    Digests30 pub proof messages tLast eLast :=
  ⟨last.1, last.2.1⟩

/-- An accepted proof of `layout30 r` has last blocks with `Digests30`. -/
theorem digests30_of_accept (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra Zq K]
    [Degree2 K] {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {proof : ByteArray}
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest)) :
    ∃ tLast eLast, Digests30 pub proof messages tLast eLast :=
  let ⟨tLast, eLast, last⟩ :=
    last30_of_accept (E := K) member layout accepted terminalSetup decoded
  ⟨tLast, eLast, last.digests⟩

/-- After a run of a script of `layout30 r` without a stop before the terminal, the fold
challenges of the terminal group on the state before the terminal are the challenges of the
sampler of the code on a message. -/
theorem drawn30_before {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public}
    {proof : ByteArray} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {messages : Array Message}
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (pub.ops.size - 1))
      (channelStart pub)).1 = .ok ()) :
    ∃ bytes, foldChallenges (layout30 r zMax rice).terminal.group bytes =
      some (drawnIn (terminalState30 pub proof messages) 7 0) := by
  have scripted' := scripted
  rw [layout] at scripted'
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted', skeleton30]
  have size : pub.ops.size - 1 = 1877 := by rw [size_skeleton erased, skeleton30_length member]
  have first : squeezeOf 7 0 (pub.ops.zipIdx.toList.take (pub.ops.size - 1)) =
      some (layout30 r zMax rice).terminal.group := by
    rw [← squeezeOf_erase, take_erase erased, size]
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl
    · exact beq_iff_eq.mp squeeze30_w26
    · exact beq_iff_eq.mp squeeze30_w27
  exact drawnIn_sampled pub proof messages 7 0 _ _ _ (by simp [channelStart]) first before

variable {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- Theorem B "←" at the terminal, the checks of the model: on a transcript that presents the
bytes of a proof of a row of `key30.aks`, with the digests `Digests30` of the last blocks, the
checks `Terminal.Passed` of the model give `Last30`: the bound of the response and the checks
(128) to (130) for the last blocks, the fold challenges of the code and the response of the
proof. -/
theorem last30_of_passed (digests : Digests30 pub proof messages tLast eLast)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (passed : o.terminal.Passed point) : Last30 (E := E) pub proof messages tLast eLast := by
  obtain ⟨reply, answered, decodedAt⟩ := presents.terminal
  subst tower
  have challenged := (Extract.Terminal.fold_of_reply _ answered decodedAt).1
  obtain ⟨-, accepts, short, -⟩ := passed
  have response : ∀ k, k = 587 → (point.wire k).data.response =
      (note30 (E := E) r pub proof messages tLast eLast).response := fun k at_ => by
    subst at_
    exact presents.reads.response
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
    rw [Prefix.wire_take le_rfl, presents.reads.statement, presents.reads.partials,
      response] at accepts'
    · exact accepts'
    · rfl

omit [Fintype Coord] [DecidableEq Coord] in
/-- Theorem B "←" at the terminal (Akita Section 8.2, (128) to (131)): for a script of
`layout30 r`, after a run without a stop before the terminal, when the payload of `z` decodes and
the last blocks have `Last30`, `terminalRun` of the code accepts on the state before the
terminal. The fold challenges of the terminal are valid and the last one is a unit because the
sampler of the code drew them (`foldChallenges_valid`, `isUnit_drawn`). -/
theorem terminal30_of_last (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (payload : Payload30 pub proof messages)
    (last : Last30 (E := E) pub proof messages tLast eLast)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (pub.ops.size - 1))
      (channelStart pub)).1 = .ok ()) :
    ∃ out, terminalRun pub.layout.terminal.shape pub.digest pub.layout.terminal.limit
      pub.layout.terminal.params full
      (terminalMessagesIn (terminalState30 pub proof messages) 7)
      (terminalChallengesIn (terminalState30 pub proof messages) 7) = .ok out := by
  have scripted' : script (layout30 r zMax rice) pub.plan = .ok pub.ops := layout ▸ scripted
  obtain ⟨bytes, drawn⟩ := drawn30_before member layout scripted before
  have frames := script30_frames member scripted'
  have tensor := frames.tensorL
  have state : terminalState30 pub proof messages = stateBefore pub proof messages pub.ops 1877 :=
    congrArg (stateBefore pub proof messages pub.ops) (by rw [frames.size])
  obtain ⟨z, payloadAt⟩ := Option.ne_none_iff_exists'.mp payload
  have response : responseIn30 pub (terminalState30 pub proof messages) = z := by
    simp [responseIn30, payloadAt]
  have fullEq : full30 pub = full := by simp [full30, terminalSetup]
  subst fullEq
  obtain ⟨eDigest, tDigest, short, accepts⟩ := last
  rw [response] at short accepts
  obtain ⟨ran, stepped⟩ := before_step pub proof messages tensor.at_
    (by rw [frames.size]; decide) before
  obtain ⟨-, width, length, long, blocks⟩ := key30_segments r member _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)))
  have linked := (terminalLink_before (E := E) (S := Key30.terminal) pub proof aligned
    tensor.rounds ran stepped tensor.after tensor.kept
    (And.right (And.right (And.right Key30.quarters))) width length long blocks (full30 pub)
    tLast).2.2.2.2
  rw [← state] at linked
  rw [layout] at payloadAt ⊢
  have norm : centeredNormSq z ≤ (layout30 r zMax rice).terminal.limit :=
    (decoded_normSq Key30.terminal payloadAt rfl _).mpr (by
      rw [responseOf_decoded Key30.terminal payloadAt]
      exact short)
  obtain ⟨count, valid⟩ := foldChallenges_valid (G := (layout30 r zMax rice).terminal.group)
    (by show 0 < Key30.terminal.innerDegree; decide) rfl drawn
  have mem : (drawnIn (terminalState30 pub proof messages) 7 0).getD
      (Key30.terminal.blocks - 1) [] ∈ drawnIn (terminalState30 pub proof messages) 7 0 := by
    rw [List.getD_eq_getElem _ _ (by
      rw [count]
      show Key30.terminal.blocks - 1 < Key30.terminal.blocks
      decide)]
    exact List.getElem_mem _
  exact (terminalRun_ok_iff (E := E) (S := Key30.terminal) (by decide)
    (And.right (And.right (And.right Key30.quarters)))
    (natCast_ne_zero_of_lt (by show 0 < 2 * (Key30.terminal.innerDegree / 4); decide)
      (by show 2 * (Key30.terminal.innerDegree / 4) < fieldModulus; decide))
    (by decide) _ _ _ _ _ payloadAt).mpr
    ⟨norm, ⟨count, valid⟩,
      isUnit_drawn (G := (layout30 r zMax rice).terminal.group) (d := Key30.terminal.innerDegree)
        5 (by decide) rfl (by show 0 < 31; decide) rfl drawn mem,
      eLast, tLast, eDigest, tDigest, by
        rw [linked]
        exact accepts⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
