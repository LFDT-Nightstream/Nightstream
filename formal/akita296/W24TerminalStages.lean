import W24TerminalData
import Fresh24Causal

/-! W24 terminal bridge adapted from Replay.JoinStage,
SuperNeo #296 (`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

private abbrev skeleton24 := skeleton (layout24 0 0)
private def earlyKeys : List Replay.Key :=
  [⟨5, "terminal_t", none⟩, ⟨5, "terminal_t_last_block_digest", none⟩]
private def lateKeys : List Replay.Key :=
  [⟨6, "terminal.e", none⟩, ⟨6, "terminal.e_last_block_digest", none⟩,
   ⟨5, "fused.point", none⟩, ⟨6, "tensor.sumcheck.point", none⟩, ⟨6, "tensor.eta", none⟩,
   ⟨6, "tensor.final_claims", none⟩] ++ earlyKeys

private theorem lastIndex : skeleton24.length - 1 = 1577 := by decide +kernel
private theorem earlyHeld : stageCut 399 ≤ 1577 ∧
    frees ((skeleton24.zipIdx.take 1577).drop (stageCut 399)) earlyKeys [] = true := by decide +kernel
private theorem lateHeld : stageCut 492 ≤ 1577 ∧
    frees ((skeleton24.zipIdx.take 1577).drop (stageCut 492)) lateKeys [] = true := by decide +kernel

def atStage (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :=
  stateBefore pub proof messages pub.ops (stageCut k)

private theorem held {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (accepted : runProof pub proof = .verdict .accept)
    (messages : Array Message) {k : ℕ} {keys : List Replay.Key}
    (ok : stageCut k ≤ 1577 ∧
      frees ((skeleton24.zipIdx.take 1577).drop (stageCut k)) keys [] = true) :
    let s := before pub proof messages
    let t := atStage pub proof messages k
    ∀ a ∈ keys, recordedIn t a = recordedIn s a ∧ t.fields.get? a = s.fields.get? a ∧
      bytesIn t a = bytesIn s a := by
  have erased : pub.ops.toList.map Op.erase = skeleton24 := by
    rw [script_erase (layout ▸ verifyProof_scripted accepted)]
    rfl
  have size : pub.ops.size - 1 = 1577 := (congrArg (· - 1) (size_skeleton erased)).trans lastIndex
  intro s t a mem
  let ops := pub.ops.zipIdx.toList
  have split : ops.take 1577 = ops.take (stageCut k) ++ (ops.take 1577).drop (stageCut k) := by
    conv_lhs => rw [← List.take_append_drop (stageCut k) (ops.take 1577)]
    rw [List.take_take, Nat.min_eq_left ok.1]
  have h := lookup_later pub proof messages (ops.take (stageCut k))
    ((ops.take 1577).drop (stageCut k)) (channelStart pub) a
    (frees_writes (joined_frees erased _ _ _ _ ok.2) mem)
  rw [← split, ← size] at h
  exact ⟨h.1.symm, h.2.1.symm, congrArg (fun v => v.getD ByteArray.empty) h.2.2.2.symm⟩

structure Stages (early late final : Replayer) : Prop where
  first : (terminalMessagesIn early 6).t = (terminalMessagesIn final 6).t
  firstDigest : (terminalMessagesIn early 6).tDigest = (terminalMessagesIn final 6).tDigest
  repeated : (terminalMessagesIn late 6).t = (terminalMessagesIn final 6).t
  repeatedDigest : (terminalMessagesIn late 6).tDigest = (terminalMessagesIn final 6).tDigest
  sent : (terminalMessagesIn late 6).e = (terminalMessagesIn final 6).e
  sentDigest : (terminalMessagesIn late 6).eDigest = (terminalMessagesIn final 6).eDigest
  point : rho late = rho final
  previous : fused late = fused final
  eta : firstIn late ⟨6, "tensor.eta", none⟩ = firstIn final ⟨6, "tensor.eta", none⟩
  claim : firstIn late ⟨6, "tensor.final_claims", none⟩ = firstIn final ⟨6, "tensor.final_claims", none⟩

theorem stagesOfRun {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (accepted : runProof pub proof = .verdict .accept) (messages : Array Message) :
    Stages (atStage pub proof messages 399) (atStage pub proof messages 492)
      (before pub proof messages) := by
  have early := held layout accepted messages earlyHeld
  have late := held layout accepted messages lateHeld
  refine ⟨congrArg (fun x => x.getD #[]) (early ⟨5, "terminal_t", none⟩ (by simp [earlyKeys])).2.1,
    (early _ (by simp [earlyKeys])).2.2,
    congrArg (fun x => x.getD #[]) (late ⟨5, "terminal_t", none⟩ (by simp [lateKeys, earlyKeys])).2.1,
    (late _ (by simp [lateKeys, earlyKeys])).2.2,
    congrArg (fun x => x.getD #[]) (late ⟨6, "terminal.e", none⟩ (by simp [lateKeys])).2.1,
    (late _ (by simp [lateKeys])).2.2,
    congrArg Array.toList (late ⟨6, "tensor.sumcheck.point", none⟩ (by simp [lateKeys])).1,
    congrArg Array.toList (late ⟨5, "fused.point", none⟩ (by simp [lateKeys])).1, ?_, ?_⟩
  · unfold firstIn
    rw [(late ⟨6, "tensor.eta", none⟩ (by simp [lateKeys])).1]
  · unfold firstIn
    rw [(late ⟨6, "tensor.final_claims", none⟩ (by simp [lateKeys])).1]

variable {early late final : Replayer}

def stateFrom (log : Log) (s : Replayer) :=
  stateOf terminal (terminalMessagesIn s 6) (lookup log s).t

theorem Stages.repeatedState (same : Stages early late final) (log : Log) :
    stateFrom log early = stateFrom log late := by
  funext i r
  simp only [stateFrom, lookup, stateOf, same.first, same.repeated,
    same.firstDigest, same.repeatedDigest]

omit [Fintype E] [DecidableEq E] in
theorem Stages.reads {b : Last} {log : Log} (same : Stages early late final)
    (listed : Listed log final b) (clean : ¬ Collision log) (v : Data E) :
    Reads final b (fill late (lookup log late) v) := by
  obtain ⟨e, t⟩ := (lookup_or_collision listed).resolve_right clean
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold fill
    dsimp only
    rw [← t]
    funext i r
    simp only [stateOf, lookup, same.repeated, same.repeatedDigest]
  · simp only [fill, row, target, same.point, same.claim]
  · simp only [fill, factor, same.point, same.previous, same.eta]
  · unfold fill
    dsimp only
    rw [← e]
    funext i
    simp only [partialsOf, lookup, same.sent, same.sentDigest]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.stagesOfRun
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Stages.repeatedState
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.Stages.reads

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
