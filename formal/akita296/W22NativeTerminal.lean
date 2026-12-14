import W22NativePackingRuns
import W22NativeTensor
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTerminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinDrawn

/-! W22 terminal link from SuperNeo #296 `Replay.LinkTerminal` and `Replay.JoinDrawn`
(`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev sk := skeleton (layout22 0 0)
private theorem termSqueeze : squeezeOf 6 0 (sk.zipIdx.take (sk.length - 1)) ==
    some (layout22 0 0).terminal.group := by decide +kernel

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

def terminalPassed (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (s : Replayer) (full : Array Fq) (z : Array ℤ) : Prop :=
    let r2 := (recordedIn s ⟨5, "fused.point", none⟩).toList
    let ρ := (recordedIn s ⟨6, "tensor.sumcheck.point", none⟩).toList
    let η := firstIn s ⟨6, "tensor.eta", none⟩
    let pack := (packPoint terminal ρ).map (Ext.into (E := E))
    let position := (positionPoint terminal ρ).map (Ext.into (E := E))
    let block := (blockPoint terminal ρ).map (Ext.into (E := E))
    (Extract.Route.euclidean normTerminal.operator normTerminal.limit).Short 0
        (zSource terminal z) ∧
      ((terminalChallengesIn s 6).fold.length = terminal.blocks ∧
        (terminalChallengesIn s 6).fold.all (sparseValid terminal.innerDegree) = true) ∧
      pack ++ (position ++ block) = ρ.map Ext.into ∧ terminal.blocks ≤ 2 ^ block.length ∧
      terminal.blockLength = 2 ^ position.length ∧
      2 * (terminal.innerDegree / 4) = 2 ^ pack.length ∧
      ∃ (eLast : Rq terminal.innerDegree) (tLast : ℕ → Rq terminal.innerDegree),
        ringDigest pub.digest eLast = (terminalMessagesIn s 6).eDigest ∧
        rowsDigestOf terminal pub.digest tLast = (terminalMessagesIn s 6).tDigest ∧
        (Extract.TerminalStatement.ofPoint (by decide : 4 * (terminal.innerDegree / 4) = terminal.innerDegree) (matrixOf terminal full)
          (stateOf terminal (terminalMessagesIn s 6) tLast) block position pack
          (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
          (firstIn s ⟨6, "tensor.final_claims", none⟩).into).Accepts
          (partialsOf terminal (terminalMessagesIn s 6) eLast)
          (challengesOf terminal (terminalChallengesIn s 6)) (zSource terminal z)

def lastState (pub : Public) (proof : ByteArray) (messages : Array Message) : Replayer :=
  stateBefore pub proof messages pub.ops (pub.ops.size - 1)

theorem Accepted.terminalPassed {pub : Public} {proof : ByteArray} {messages : Array Message}
    {full : Array Fq} (h : Accepted pub proof messages full) {z : Array ℤ}
    (payload : Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (lastState pub proof messages) 6).payload = some z) :
    Native.terminalPassed E pub (lastState pub proof messages) full z := by
  have layout := h.layout
  have scripted := h.scripted
  have ends := h.ends
  have terminalSetup := h.terminalSetup
  have accepted := h.ran
  have decoded := h.decoded
  have terminalAt := (script22 (layout ▸ scripted)).2.1
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  obtain ⟨tensorAt, rounds, _, after, _, kept⟩ := terminalFrame (layout ▸ scripted)
  have first : squeezeOf 6 0 (pub.ops.zipIdx.toList.take (pub.ops.size - 1)) =
      some Registered.layout.terminal.group := by
    rw [← squeezeOf_erase, take_erase erased, size_skeleton erased]
    exact beq_iff_eq.mp termSqueeze
  obtain ⟨bytes, drawn⟩ := drawnIn_sampled pub proof messages 6 0 _ _ _
    (by simp [channelStart]) first (before_of_replay pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 _)
  have quarter : 4 * (terminal.innerDegree / 4) = terminal.innerDegree := by decide
  unfold Native.terminalPassed
  unfold lastState at payload ⊢
  cases pub with
  | mk layout' plan session descriptor groups slot setupRows seed setup =>
  subst layout
  have width : 2 * (terminal.innerDegree / 4) = 2 ^ Nat.log 2 (terminal.innerDegree / 2) := by decide
  have length : terminal.blockLength = 2 ^ Nat.log 2 terminal.blockLength := by decide
  have long : Nat.log 2 (terminal.innerDegree / 2) + Nat.log 2 terminal.blockLength ≤ trace₅.tail := by decide
  have blocks : terminal.blocks ≤ 2 ^ (trace₅.tail -
      (Nat.log 2 (terminal.innerDegree / 2) + Nat.log 2 terminal.blockLength)) := by decide
  obtain ⟨small, challenges, eLast, tLast, eDigest, tDigest, accepts⟩ :=
    verifyProof_terminal_accepts (E := E) _ proof scripted ends terminalSetup accepted decoded
      terminalAt rfl 5 (by show 2 ^ (5 + 1) = terminal.innerDegree; decide) quarter
      (cast_ne_zero (by show 0 < 2 * (terminal.innerDegree / 4); decide)
        (by show 2 * (terminal.innerDegree / 4) < NightstreamFPrime.Spec.fieldModulus; decide))
      (by show 1 ≤ terminal.blocks; decide) rfl (by show 0 < 31; decide) rfl drawn payload
  obtain ⟨segments, blocked, positioned, packed, linked⟩ := verifyProof_terminalLink (E := E)
    (S := terminal) _ proof scripted ends terminalSetup accepted decoded tensorAt rounds after
    kept quarter width length long blocks full tLast
  have short : vecNormSq (zSource terminal z) ≤ normTerminal.limit := by
    rw [← responseOf_decoded terminal payload]
    exact (decoded_normSq terminal payload rfl _).mp small
  refine ⟨short, challenges, segments, blocked, positioned, packed, eLast, tLast, eDigest, tDigest,
    ?_⟩
  rw [← linked]
  exact accepts

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.Accepted.terminalPassed
