import W22AuthorizedTransaction
import W22NativeCheckpoints
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Exec.IVC Exec.IVC.Lane CompressedTranscript
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

theorem Decoded.extWord_into (v : E) : (extWord v).into = (v : E) := by
  apply Degree2.coords.injective
  rw [Ext.into, AlgEquiv.apply_symm_apply]
  change ((extWord v).toE = Fq2.toQA v)
  simp [extWord, Ext.toE, Fq.toZq_ofNat, Fq2.toQA, Exec.toZ]
  rfl

theorem Decoded.claim_point (s : Decoded) (x : DirectReplay.Draws) :
    (s.claim x).point.toList.map (Ext.into : Ext → E) = List.ofFn x.main ∧
    (s.claim x).value.toList.map (Ext.into : Ext → E) = [s.file.witnessValue] := by
  simp [claim, extWord_into]

namespace Transaction

structure ReplayResult where
  source : Decoded
  key : CompressedTranscript.Key
  trace : DirectFile.Replay
  draws : DirectReplay.Draws

def run (params : Fin 3 → CompressedPrefix.State) (raw : List UInt8) : Option ReplayResult := do
  let s ← read raw
  let k ← CompressedTranscript.Key.read key30Bytes
  let r ← s.replay k params
  let x ← Decoded.draws r
  return ⟨s, k, r, x⟩

variable (d : Setup) (a : Seed)

def parameters (i : Fin 3) := parameterWords i (job d i).native a

noncomputable def verify (raw : List UInt8) : Option ReplayResult := do
  let b ← run (parameters d a) raw
  guard (DirectReplay.verify d a b.source.packet.output b.source.file b.draws b.source.rounds)
  guard (b.source.openingOK b.trace b.draws)
  return b

variable {raw : List UInt8} {b : ReplayResult}

theorem ran (ok : run (parameters d a) raw = some b) :
    read raw = some b.source ∧ b.key.bytes = key30Bytes ∧
    DirectFile.replay b.key (fun i => (((registry d).direct a).circuits.lane i).scheme.key)
      b.source.packet.state b.source.file = some b.trace ∧ Decoded.draws b.trace = some b.draws := by
  obtain ⟨s, found, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨k, key, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨r, replay, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨x, draws, ok⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj ok
  exact ⟨found, ((CompressedTranscript.Key.read_iff ..).mp key).symm, (s.registered_eq d a k).symm.trans replay, draws⟩

theorem verified (ok : verify d a raw = some b) :
    run (parameters d a) raw = some b ∧
    (DirectReplay.transcript d a b.source.packet.output b.source.file b.draws
      b.source.rounds).Checked b.source.file.witnessValue ∧
    verifyProof (b.source.publication b.trace b.draws) b.source.opening = .verdict .accept := by
  obtain ⟨s, found, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_, pass, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_, opened, ok⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj ok
  exact ⟨found, DirectReplay.checked d a b.source.packet.output b.source.file b.draws
    b.source.rounds (by simpa [guard] using pass),
    (b.source.opening_iff b.trace b.draws).mp (by simpa [guard] using opened)⟩

theorem checkpoints (ok : verify d a raw = some b) :
    raw = encode b.source.packet.encode ∧ b.key.bytes = key30Bytes ∧
    Fresh24.Transaction.check (registry d).tx
      (W22.Public.endpoints ((registry d).direct a) ((registry d).shape a)
        (DirectReplay.output d a b.source.packet.output)) = true ∧
    (DirectReplay.transcript d a b.source.packet.output b.source.file b.draws
      b.source.rounds).Checked b.source.file.witnessValue ∧
    (b.source.claim b.draws).Shaped W22.Registered.group ∧
    ∃ messages full z, W22.Native.Checkpoints E
      (b.source.publication b.trace b.draws).sealed b.source.opening messages full z := by
  obtain ⟨runOK, early, proof⟩ := verified d a ok
  obtain ⟨parsed, key, _⟩ := ran d a runOK
  obtain ⟨same, decoded⟩ := reads parsed
  exact ⟨same, key, Packet.terminal d a decoded, early, W22.Native.registeredCheckpoints E
    ⟨b.trace.session.toArray⟩ (b.source.claim b.draws) b.source.opening proof⟩

end Transaction

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Decoded.extWord_into
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Decoded.claim_point
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.ran
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.verified
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.checkpoints
