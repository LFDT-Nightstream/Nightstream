import Fresh24Accepted
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTerminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinDrawn

/-! W24 terminal link from SuperNeo #296 `Replay.LinkTerminal` and `Replay.JoinDrawn`
(`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev sk := skeleton (layout24 0 0)
private theorem lastIndex : sk.length - 1 = 1577 := by decide +kernel
private theorem tensorEnd : (sk[1569]?).any (isTensorEnd 6 trace₅.tail) = true := by decide +kernel
private theorem tensorRounds : roundsAt (sk.zipIdx.take 1569) ⟨6, "tensor.sumcheck", none⟩
    trace₅.tail 2 = true := by decide +kernel
private theorem tensorHeld : frees ((sk.zipIdx.take 1577).drop 1569) (tensorKeys 5)
    [⟨6, "tensor.sumcheck", none⟩] = true := by decide +kernel
private theorem termSqueeze : squeezeOf 6 0 (sk.zipIdx.take 1577) ==
    some (layout24 0 0).terminal.group := by decide +kernel

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

def terminalPassed (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) (full : Array Fq) (z : Array ℤ) : Prop :=
    let s := stateBefore pub proof messages pub.ops (pub.ops.size - 1)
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

private theorem terminalPassed_of_replay {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    {z : Array ℤ} (payload : Golomb.decode (layout24 zMax rice).terminal.params
      (terminalMessagesIn (stateBefore pub proof messages pub.ops (pub.ops.size - 1)) 6).payload = some z) :
    terminalPassed E pub proof messages full z := by
  have scripted := verifyProof_scripted accepted
  obtain ⟨ends, terminalAt, _⟩ := script24 (layout ▸ scripted)
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have size : pub.ops.size - 1 = 1577 := (congrArg (· - 1) (size_skeleton erased)).trans lastIndex
  have tensorAt := erased_check erased (erased_matched (fun _ h => isTensorEnd_sound h) tensorEnd)
  have rounds := joined_roundsAt erased _ _ _ _ tensorRounds
  have after : 1569 ≤ pub.ops.size - 1 := size ▸ by decide
  have kept : frees ((pub.ops.zipIdx.toList.take (pub.ops.size - 1)).drop 1569) (tensorKeys 5)
      [⟨6, "tensor.sumcheck", none⟩] = true := size ▸ joined_frees erased _ _ _ _ tensorHeld
  have first : squeezeOf 6 0 (pub.ops.zipIdx.toList.take (pub.ops.size - 1)) =
      some (layout24 zMax rice).terminal.group := by
    rw [← squeezeOf_erase, take_erase erased, size]
    exact beq_iff_eq.mp termSqueeze
  obtain ⟨bytes, drawn⟩ := drawnIn_sampled pub proof messages 6 0 _ _ _
    (by simp [channelStart]) first (before_of_replay pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 _)
  have quarter : 4 * (terminal.innerDegree / 4) = terminal.innerDegree := by decide
  unfold terminalPassed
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

theorem terminalAccepted (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray) (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full) :
    ∃ messages z, decode pub.ops proof = .ok (messages, 0) ∧
      Golomb.decode pub.layout.terminal.params
          (terminalMessagesIn (stateBefore pub.sealed proof messages pub.ops (pub.ops.size - 1)) 6).payload =
        some z ∧ terminalPassed E pub.sealed proof messages full z := by
  obtain ⟨_, messages, decoded, _, _, _, _, out, checked⟩ := accepted24 pub proof layout accepted terminalSetup
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  cases payload : Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (stateBefore pub.sealed proof messages pub.ops (pub.ops.size - 1)) 6).payload with
  | none => rw [terminalRun_decode _ _ payload] at checked; cases checked
  | some z =>
    exact ⟨messages, z, decoded, payload, terminalPassed_of_replay pub.sealed proof layout ran
      terminalSetup decoded (layout ▸ payload)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.terminalAccepted

end ProtogaLattice.Akita.Fresh24
