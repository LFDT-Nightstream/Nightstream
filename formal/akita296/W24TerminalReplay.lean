import Fresh24Checkpoints
import W24LinkChecks
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinSlots
import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun20

/-! W24 terminal bridge adapted from Fresh24Terminal and Replay.VerifierRun20,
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

def before (pub : Public) (proof : ByteArray) (messages : Array Message) :=
  stateBefore pub proof messages pub.ops (pub.ops.size - 1)

def rho (s : Replayer) := (recordedIn s ⟨6, "tensor.sumcheck.point", none⟩).toList
def fused (s : Replayer) := (recordedIn s ⟨5, "fused.point", none⟩).toList
def factor (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (s : Replayer) : E :=
  mle ((rho s).map Ext.into)
    (tensorWeight ((fused s).tail.map Ext.into) (firstIn s ⟨6, "tensor.eta", none⟩).into)
def target (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (s : Replayer) : E :=
  (firstIn s ⟨6, "tensor.final_claims", none⟩).into

structure Last where
  e : Rq terminal.innerDegree
  t : ℕ → Rq terminal.innerDegree

def statement (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (s : Replayer) (full : Array Fq) (b : Last) : TerminalStatement terminal E :=
  Extract.TerminalStatement.ofPoint (m := 16) rfl (matrixOf terminal full)
    (stateOf terminal (terminalMessagesIn s 6) b.t)
    ((blockPoint terminal (rho s)).map Ext.into)
    ((positionPoint terminal (rho s)).map Ext.into)
    ((packPoint terminal (rho s)).map Ext.into) (factor E s) (target E s)

def Digests (pub : Public) (s : Replayer) (b : Last) : Prop :=
  pub.digest (eInput b.e) = (terminalMessagesIn s 6).eDigest ∧
    pub.digest (tInput terminal b.t) = (terminalMessagesIn s 6).tDigest

def Reconstructed (pub : Public) (s : Replayer) (full : Array Fq) (b : Last) : Prop :=
  ∃ e t, lastBlocks terminal pub.layout.terminal.limit pub.layout.terminal.params full
    (terminalMessagesIn s 6) (terminalChallengesIn s 6) = some (e, t) ∧
    eInput b.e = eBytes terminal e ∧ tInput terminal b.t = tBytes terminal t

def Equations (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (s : Replayer) (full : Array Fq) (z : Array ℤ) (b : Last) : Prop :=
  (statement E s full b).Accepts (partialsOf terminal (terminalMessagesIn s 6) b.e)
    (challengesOf terminal (terminalChallengesIn s 6)) (zSource terminal z)

structure Record (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (s : Replayer) (full : Array Fq) (z : Array ℤ) (b : Last) : Prop where
  decoded : Golomb.decode pub.layout.terminal.params (terminalMessagesIn s 6).payload = some z
  short : vecNormSq (zSource terminal z) ≤ normTerminal.limit
  point : (rho s).length = 16
  previous : (fused s).tail.length = 16
  sampled : ∃ bytes, foldChallenges ⟨6, 64, 64, 31, 11, true⟩ bytes = some (drawnIn s 6 0)
  reconstructed : Reconstructed pub s full b
  digests : Digests pub s b
  equations : Equations E s full z b

private abbrev sk := skeleton (layout24 0 0)
private theorem lastIndex : sk.length - 1 = 1577 := by decide +kernel
private theorem tensorEnd : (sk[1569]?).any (isTensorEnd 6 trace₅.tail) = true := by decide +kernel
private theorem tensorRounds : roundsAt (sk.zipIdx.take 1569) ⟨6, "tensor.sumcheck", none⟩
    trace₅.tail 2 = true := by decide +kernel
private theorem tensorHeld : frees ((sk.zipIdx.take 1577).drop 1569) (tensorKeys 5)
    [⟨6, "tensor.sumcheck", none⟩] = true := by decide +kernel
private theorem termSqueeze : squeezeOf 6 0 (sk.zipIdx.take 1577) ==
    some (layout24 0 0).terminal.group := by decide +kernel

theorem recordOfRun {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (accepted : runProof pub proof = .verdict .accept)
    (cp : Checkpoints E pub proof messages full z) :
    ∃ b, Record E pub (before pub proof messages) full z b := by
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
    (by simp [channelStart]) first (before_of_replay pub proof messages cp.replayed _)
  obtain ⟨len, tail, _⟩ := verifyProof_tensorLink (E := E) pub proof scripted ends cp.terminalSetup
    accepted cp.decoded tensorAt rounds after kept (fun _ => 0)
  obtain ⟨msgs, decoded, _, _, _, _, _, _, term⟩ :=
    verifyProof_accept pub proof scripted ends cp.terminalSetup accepted
  rw [cp.decoded] at decoded
  cases decoded
  obtain ⟨out, checked⟩ := term _ _ terminalAt
  have shape : pub.layout.terminal.shape = terminal := by rw [layout]; rfl
  rw [shape] at checked
  obtain ⟨⟨eb, tb⟩, _, _, found⟩ := lastBlocks_of_ok terminal checked
  obtain ⟨short, _, _, _, _, _, e, t, de, dt, ok⟩ := cp.terminal
  refine ⟨⟨e, t⟩, cp.response, short, len, tail, ⟨bytes, drawn⟩, ⟨eb, tb, found, ?_⟩,
    ⟨de, dt⟩, ok⟩
  exact lastBlocks_unique (E := E) terminal rfl (by decide) (by decide)
    found cp.response (eLast := e) (tLast := t) ok.evaluation ok.inner

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.recordOfRun

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
