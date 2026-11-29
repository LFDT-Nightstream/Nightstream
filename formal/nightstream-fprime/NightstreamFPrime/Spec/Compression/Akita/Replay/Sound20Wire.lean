import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Closed
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Digest
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStagePage
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDigest
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundWire

/-! The wire messages of the recording prover of `key20.aks` and the transcript of a prover
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraph
"The prover P", and Section 10.3; `docs/akita-work/w22/design.md`, section "The assembly").
`Replay/SoundWire.lean` has the theorems for each schedule.

- `tower20_protocol`, `final_length20`, `final_wire20`, `final_reply20`: the transcript of a
  prover for `tower20`.
- `wires20`: the wire messages of an output of the recording prover. `closedProver20`: the
  recording prover on a closed run with these wire messages as its output.
  `wires20_model`, `closedProver20_model`: they are the definitions of the instances `pages20`
  and `model20` of `Replay/VerifierRun20.lean`.
- `stageIndex20_last`, `quietLast20_of`, `stageIndex20_succ_le_last`: the terminal is after the
  draws of the stage 472.
- `wires20_guard`: for an accepted proof, the base of each stage and the digest inputs of the two
  last blocks are queries of the verifier. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address wireAddress)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

section Transcript

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  (pub : Public) (block : Key20.root.Block → Coord)
  (block₁ : Fin Key20.level₁.shape.blocks → Coord) (block₂ : Fin Key20.level₂.shape.blocks → Coord)
  (block₃ : Fin Key20.level₃.shape.blocks → Coord) (block₄ : Fin Key20.level₄.shape.blocks → Coord)
  (block₅ : Fin Key20.level₅.shape.blocks → Coord) (blockL : Fin Key20.terminal.blocks → Coord)
  (stage : ℕ)
  (prover : OracleComp (Address (Key20.Wire E) total) (Option Coord → CodeSlot E)
    (ℕ → Key20.Wire E))
  (table : Address (Key20.Wire E) total → Option Coord → CodeSlot E)

/-- The protocol of `tower20` is the protocol of the stage inputs `Prefix`. -/
theorem tower20_protocol :
    (tower20 (E := E) pub block block₁ block₂ block₃ block₄ block₅ blockL total stage).body.protocol =
      Extract.transcript total
        (tower20 pub block block₁ block₂ block₃ block₄ block₅ blockL total stage).accepts :=
  rfl

/-- The transcript of a prover for `tower20` has each stage. -/
theorem final_length20 :
    ((tower20 (E := E) pub block block₁ block₂ block₃ block₄ block₅ blockL total
      stage).body.protocol.final prover table).rest.length = total :=
  Extract.final_length
    (accept := (tower20 pub block block₁ block₂ block₃ block₄ block₅ blockL total stage).accepts)
    prover table

/-- The wire message `k` of the transcript of a prover for `tower20` is the message `k` of its
proof. -/
theorem final_wire20 {k : ℕ} (le : k ≤ total) :
    ((tower20 (E := E) pub block block₁ block₂ block₃ block₄ block₅ blockL total
      stage).body.protocol.final prover table).wire k = prover.run table k :=
  Extract.final_wire
    (accept := (tower20 pub block block₁ block₂ block₃ block₄ block₅ blockL total stage).accepts)
    prover table le

/-- The answer `k` of the transcript of a prover for `tower20`, whose proof has the pages
`stagePage20 … j` as its messages `j ≤ k`, is the answer of the table at the key
`addressAt20 … k`. -/
theorem final_reply20 {pages : Public} {proof : ByteArray} {messages : Array Message}
    {tLast : ℕ → Rq Key20.terminal.innerDegree} {eLast : Rq Key20.terminal.innerDegree} {k : ℕ}
    (below : k < total)
    (wires : ∀ j ≤ k, prover.run table j = stagePage20 pages proof messages tLast eLast j) :
    ((tower20 (E := E) pub block block₁ block₂ block₃ block₄ block₅ blockL total
      stage).body.protocol.final prover table).reply k =
      some (table (addressAt20 pages proof messages tLast eLast total k)) :=
  (Extract.final_reply
    (accept := (tower20 pub block block₁ block₂ block₃ block₄ block₅ blockL total stage).accepts)
    prover table below).trans
    (congrArg (fun key => some (table key))
      (Extract.wireAddress_congr (other := stagePage20 pages proof messages tLast eLast) wires
        total))

end Transcript

section Wires

variable {L B C S D : ℕ}

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {Result Store : Type}

/-- The wire messages of an output of `prover20` (the bytes of a proof with a result, the
answered queries, a cache and the record of the digest queries): the pages `stagePage20` of the
bytes and their decoded messages, with the answers of the answered queries in the sponge of
`pub0`, and with the last blocks of the record at the two digests of the stage 472. -/
noncomputable def wires20 (pub0 : Public)
    (out : ((ByteArray × Result) ×
      List ((Sponge.Base L B C × Sponge.Y S C) ⊕ (Sponge.Str D × Bytes 32))) ×
        Store × List (Sponge.Str D × Bytes 32)) (k : ℕ) : Key20.Wire E :=
  stagePage20 (pub0.reideal (some (answerOf (logTable out.1.2)))) out.1.1.1
    (messagesOf pub0.ops out.1.1.1)
    (tFound (recordOf out.2.2) (tDigestAt (pub0.reideal (some (answerOf (logTable out.1.2))))
      out.1.1.1 (messagesOf pub0.ops out.1.1.1) 472))
    (eFound (recordOf out.2.2) (eDigestAt (pub0.reideal (some (answerOf (logTable out.1.2))))
      out.1.1.1 (messagesOf pub0.ops out.1.1.1) 472)) k

/-- The wire messages of the interface `pages20` are `wires20`. -/
theorem wires20_model (pub0 : Public) :
    (pages20 E).wires (L := L) (B := B) (C := C) (S := S) (D := D) (Result := Result)
        (Store := Store) pub0 =
      wires20 (E := E) pub0 := by
  funext out k
  unfold Paged.wires wires20
  rw [show (pages20 E).tDigestAt = tDigestAt from rfl,
    show (pages20 E).eDigestAt = eDigestAt from rfl, show (pages20 E).n - 1 = 472 from rfl]
  rfl

end Wires

section Prover

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord) (pub0 : Public) {Result : Type}
  (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key20.Wire E) total

/-- The recording prover of `key20.aks` with no named key on the closed run of `run`, with its
wire messages `wires20` as the output. -/
noncomputable def closedProver20
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (ByteArray × Result)) : OracleComp Addr Reply (ℕ → Key20.Wire E) :=
  (Simulate.compDeps (resolveAt total pub0) (fun _ => [])
    (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) aux hash
    (run.closed (deps20 S)).logged (fun _ => none) [] aux).map (wires20 pub0)

/-- The recording prover of the interface `model20` is `closedProver20`. -/
theorem closedProver20_model :
    (model20 (E := E) (Coord := Coord)).closedProver (L := L) (B := B) (C := C) (S := S) (D := D)
        (total := total) (Result := Result)
        ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ pub0 =
      closedProver20 block block₁ block₂ block₃ block₄ block₅ blockL pub0 := by
  funext aux hash run
  unfold Model.closedProver closedProver20
  rw [show (model20 (E := E) (Coord := Coord)).wires (L := L) (B := B) (C := C) (S := S) (D := D)
      (Result := Result) pub0 = wires20 pub0 from wires20_model pub0]
  rfl

end Prover

section Last

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {a : List Duplex.Event → ℕ → ByteArray}

/-- On a script of `layout20`, the wire message 473 is on the state before the operation
1521. -/
theorem stageIndex20_last (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) :
    stageIndex20 pub 473 = 1521 := by
  have size : pub.ops.size = 1522 := by rw [size_skeleton erased, skeleton20_length]
  unfold stageIndex20
  rw [ite_eq_right (by decide), size]

/-- On a script of `layout20`, the draws of the stage 472 end before the terminal, and no
operation after them and before the terminal is a work or a draw. -/
theorem quietLast20_of (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) {k : ℕ}
    (top : k = 472) :
    stageIndex20 pub k + 1 + drawCount20 k ≤ stageIndex20 pub 473 ∧
      ∀ x ∈ (pub.ops.zipIdx.toList.take (stageIndex20 pub 473)).drop
        (stageIndex20 pub k + 1 + drawCount20 k), isWork x.1 = false ∧ isDraw x.1 = false :=
  table20.quietLast_of erased (congrArg Nat.succ top)

/-- On a script of `layout20`, the squeeze of the work of each stage is before the terminal. -/
theorem stageIndex20_succ_le_last (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    {j : ℕ} (inside : j < 473) : stageIndex20 pub j + 1 ≤ stageIndex20 pub 473 :=
  table20.stageIndex_succ_le_last erased inside

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

end Last

section Equal

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {L B C S D : ℕ}
  {Result Store : Type}

/-- The hypotheses of `Paged.wires_eq` on the answered queries and on the digest queries hold for
the queries of the verifier: for an accepted proof of `layout20` with last blocks `Last20`, the
base of each stage is a query of the verifier, and the digest inputs of the two last blocks are
queries of the verifier. -/
theorem wires20_guard {pubV : Public} {zMax rice : ℕ} (layout : pubV.layout = layout20 zMax rice)
    {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32} {proof : ByteArray}
    (accepted : verifyProof (pubV.withOracles fs hash) proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Key20.terminal.innerDegree}
    {eLast : Rq Key20.terminal.innerDegree}
    (last : Last20 (E := E) (pubV.withOracles fs hash).sealed proof messages tLast eLast) :
    (∀ j, j < 473 → ∀ base : Sponge.Base L B C,
      base.events = eventsAt20 (pubV.withOracles fs hash).sealed proof messages j →
        Sum.inl base ∈ (verifierRun pubV proof).trace fs hash) ∧
      Sum.inr (strOf (tInput Key20.terminal tLast) ((size_tInput20 tLast).trans_le fits)) ∈
        (verifierRun pubV proof).trace fs hash ∧
      Sum.inr (strOf (eInput eLast)
        ((size_eInput20 eLast).trans_le (Nat.le_trans (by decide) fits))) ∈
        (verifierRun pubV proof).trace fs hash :=
  (pages20 E).wires_guard ⟨zMax, rice, layout⟩ accepted decoded fits last

end Equal

end NightstreamFPrime.Spec.Compression.Akita.Replay
