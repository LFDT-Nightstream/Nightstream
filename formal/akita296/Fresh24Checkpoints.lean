import Fresh24PackingLinks
import Fresh24Tensor
import Fresh24Terminal
import Fresh24Sealed

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def foldState (pub : Public) (proof : ByteArray) (messages : Array Message) (level : Fin 6) : Replayer :=
  stateBefore pub proof messages pub.ops (fusedIndex pub.layout level)

def foldSetup (pub : Public) (level : Fin 6) : Array Fq :=
  (pub.setupFor (fold24 level).setupCount).getD #[]

structure Checkpoints (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) (full : Array Fq) (z : Array ℤ) : Prop where
  decoded : decode pub.ops proof = .ok (messages, 0)
  replayed : (replay pub pub.ops proof messages).1 = none
  terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full
  foldSetups : ∀ level, pub.setupFor (fold24 level).setupCount = some (foldSetup pub level)
  root : ∀ w flat, rootPassed E pub (foldState pub proof messages 0) (foldSetup pub 0) w flat
  first : ∀ w, firstPassed E pub (foldState pub proof messages 1) (foldSetup pub 1) w
  second : ∀ w, secondPassed E pub (foldState pub proof messages 2) (foldSetup pub 2) w
  traces : ∀ stage w, tracePassed E stage pub (foldState pub proof messages stage.level)
    (foldSetup pub stage.level) w
  offload : offloadLinked (foldState pub proof messages 0) (foldState pub proof messages 1)
  packing : packingLinked E pub (foldState pub proof messages 1) (foldState pub proof messages 2)
    (foldSetup pub 2)
  tensors : ∀ stage, traceLinked E stage pub (foldState pub proof messages stage.level)
    (foldSetup pub stage.level)
  response : Golomb.decode pub.layout.terminal.params
    (terminalMessagesIn (stateBefore pub proof messages pub.ops (pub.ops.size - 1)) 6).payload = some z
  terminal : terminalPassed E pub proof messages full z

private theorem sameMessages {ops : Array Op} {proof : ByteArray} {left right : Array Message}
    (l : decode ops proof = .ok (left, 0)) (r : decode ops proof = .ok (right, 0)) : left = right := by
  rw [l] at r
  cases r
  rfl

private theorem setupEq {pub : Public} {level : Fin 6} {setup : Array Fq}
    (expanded : pub.setupFor (fold24 level).setupCount = some setup) : foldSetup pub level = setup := by
  simp [foldSetup, expanded]

theorem checkpointsOfAccept (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    {zMax rice : ℕ} (pub : Public) (proof : ByteArray) (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept) :
    pub.shaped = true ∧ ∃ messages full z, Checkpoints E pub.sealed proof messages full z := by
  obtain ⟨full, fullFound⟩ := terminalSetupOfAccept pub proof layout accepted
  obtain ⟨shaped, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  have scripted := verifyProof_scripted ran
  obtain ⟨ends, _, _, _, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at levels
  obtain ⟨messages, decoded, replayed⟩ := verifyProof_replay pub.sealed proof scripted ends fullFound ran
  obtain ⟨mp, hp, ⟨s₀, h₀, zero⟩, ⟨s₁, h₁, one⟩, ⟨s₂, h₂, two⟩⟩ :=
    packingAccepted E pub proof layout accepted fullFound
  obtain ⟨mt, ht, traces⟩ := traceAccepted E pub proof layout accepted fullFound
  obtain ⟨ml, _, hl, hl₂, carried, pack⟩ := packingLinks E pub proof layout accepted fullFound
  obtain ⟨mx, hx, links⟩ := traceLinks E pub proof layout accepted fullFound
  obtain ⟨mf, z, hf, response, terminal⟩ := terminalAccepted E pub proof layout accepted fullFound
  have : mp = messages := sameMessages hp decoded
  subst mp
  have : mt = messages := sameMessages ht decoded
  subst mt
  have : ml = messages := sameMessages hl decoded
  subst ml
  have : mx = messages := sameMessages hx decoded
  subst mx
  have : mf = messages := sameMessages hf decoded
  subst mf
  refine ⟨shaped, messages, full, z, ⟨decoded, replayed, fullFound, ?_, ?_, ?_, ?_, ?_, carried, ?_, ?_,
    response, terminal⟩⟩
  · intro level
    obtain ⟨_, expanded⟩ := verifyProof_setupFor pub.sealed proof scripted ends fullFound ran decoded
      (levels level).1.at_
    rwa [setupEq expanded]
  · rw [setupEq h₀]
    exact zero
  · rw [setupEq h₁]
    exact one
  · rw [setupEq h₂]
    exact two
  · intro stage
    obtain ⟨_, expanded, run⟩ := traces stage
    rw [setupEq expanded]
    exact run
  · rw [setupEq hl₂]
    exact pack
  · intro stage
    obtain ⟨_, expanded, linked⟩ := links stage
    rw [setupEq expanded]
    exact linked

#audit_axioms ProtogaLattice.Akita.Fresh24.checkpointsOfAccept

end ProtogaLattice.Akita.Fresh24
