import W22NativeLinks
import W22NativeTraceRuns
import W22NativeTerminal

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

theorem rowGroups :
    (fold22 0).groups = [⟨(root.shape 0).blocks, (root.shape 0).innerDegree,
      root.carrierDegree 0, 31, 10, false⟩] ∧
    (fold22 1).groups = [⟨level₁.shape.blocks, level₁.shape.innerDegree,
      level₁.opening.carrierDegree, 31, 0, false⟩] ∧
    (fold22 2).groups = [⟨level₂.shape.blocks, level₂.shape.innerDegree,
      level₂.opening.carrierDegree, 31, 10, false⟩] ∧
    (∀ stage : TraceStage, (fold22 stage.level).groups = [⟨stage.spec.shape.blocks,
      stage.spec.shape.innerDegree, stage.spec.opening.carrierDegree, 31, 11, true⟩]) ∧
    Registered.layout.terminal.group = ⟨terminal.blocks, terminal.innerDegree,
      terminal.innerDegree, 31, 11, true⟩ := by
  exact ⟨rfl, rfl, rfl, fun stage => by cases stage <;> rfl, rfl⟩

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

structure ReplayChecks (pub : Public) (state : Fin 6 → Replayer) (last : Replayer)
    (full : Array Fq) (z : Array ℤ) : Prop where
  layout : pub.layout = Registered.layout
  terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full
  foldSetups : ∀ level, pub.setupFor (fold22 level).setupCount = some (foldSetup pub level)
  root : ∀ w, rootPassed E pub (state 0) (foldSetup pub 0) w
  packing : ∀ stage w, packingPassed E stage pub (state stage.level) (foldSetup pub stage.level) w
  traces : ∀ stage w, tracePassed E stage pub (state stage.level) (foldSetup pub stage.level) w
  packingLinks : ∀ stage, packingLinked E stage pub (state stage.previous) (state stage.level)
    (foldSetup pub stage.level)
  tensors : ∀ stage, traceLinked E stage pub (state stage.level) (foldSetup pub stage.level)
  response : Golomb.decode pub.layout.terminal.params (terminalMessagesIn last 6).payload = some z
  terminal : terminalPassed E pub last full z

structure Checkpoints (pub : Public) (proof : ByteArray) (messages : Array Message)
    (full : Array Fq) (z : Array ℤ) : Prop extends
    ReplayChecks E pub (foldState pub proof messages) (lastState pub proof messages) full z where
  scripted : script pub.layout pub.plan = .ok pub.ops
  decoded : decode pub.ops proof = .ok (messages, 0)
  work : works pub pub.ops proof messages = true
  replayed : (replay pub pub.ops proof messages).1 = none

theorem checkpointsOfRun (pub : Public) (proof : ByteArray) (layout : pub.layout = Registered.layout)
    (ran : runProof pub proof = .verdict .accept) :
    ∃ messages full z, Checkpoints E pub proof messages full z := by
  have scripted : script pub.layout pub.plan = .ok pub.ops := verifyProof_scripted (pub := pub) ran
  obtain ⟨ends, last, _⟩ := script22 (layout ▸ scripted)
  obtain ⟨full, setup⟩ := Registered.setupOfLast pub proof scripted last ran
  obtain ⟨messages, decoded, work, replayed, _, _, _, _, term⟩ :=
    verifyProof_accept pub proof scripted ends setup ran
  obtain ⟨out, checked⟩ := term _ _ last
  have h : Accepted pub proof messages full := ⟨layout, ran, setup, decoded⟩
  cases payload : Golomb.decode pub.layout.terminal.params
      (terminalMessagesIn (lastState pub proof messages) 6).payload with
  | none =>
    unfold lastState at payload
    erw [terminalRun_decode _ _ payload] at checked
    cases checked
  | some z =>
    exact ⟨messages, full, z, ⟨⟨layout, setup, h.expanded, h.rootPassed E, h.packingPassed E,
      h.tracePassed E, h.packingLinked E, h.traceLinked E, payload, h.terminalPassed payload⟩,
      scripted, decoded, work, replayed⟩⟩

theorem checkpointsOfAccept (pub : Public) (proof : ByteArray) (layout : pub.layout = Registered.layout)
    (accepted : verifyProof pub proof = .verdict .accept) :
    pub.shaped = true ∧ ∃ messages full z, Checkpoints E pub.sealed proof messages full z := by
  obtain ⟨shaped, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  exact ⟨shaped, checkpointsOfRun E pub.sealed proof layout ran⟩

theorem registeredCheckpoints (session : ByteArray) (claim : Statement) (proof : ByteArray)
    (accepted : verifyProof (Registered.publicInput session claim) proof = .verdict .accept) :
    claim.Shaped Registered.group ∧ ∃ messages full z,
      Checkpoints E (Registered.publicInput session claim).sealed proof messages full z := by
  obtain ⟨shaped, checks⟩ := checkpointsOfAccept E _ proof rfl accepted
  exact ⟨(Registered.shaped session claim).mp shaped, checks⟩

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.rowGroups
#audit_axioms ProtogaLattice.Akita.W22.Native.checkpointsOfRun
#audit_axioms ProtogaLattice.Akita.W22.Native.checkpointsOfAccept
#audit_axioms ProtogaLattice.Akita.W22.Native.registeredCheckpoints
