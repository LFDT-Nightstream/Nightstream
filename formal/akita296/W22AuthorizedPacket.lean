import W22AuthorizedEnvelope
import W22AuthorizedLedger
import W22AuthorizedParams
import W22DirectReplay
import W22ReplayKeyAcceptance

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec IVC IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.Transaction (check Boundary commitment)
attribute [local instance] Circuit.fact_nonSquare_v1

namespace Packet

variable {raw : PieceWire.Bytes} {p : Packet} {f : File}

theorem decoded :
    decodeFile raw = some (p, f) ↔
      read raw = some p ∧ check tx (endpoints p.output) = true ∧ p.file = some f := by
  constructor
  · intro accepted
    obtain ⟨v, parsed, rest⟩ := Option.bind_eq_some_iff.mp accepted
    obtain ⟨_, txOK, rest⟩ := Option.bind_eq_some_iff.mp rest
    obtain ⟨k, fileOK, rest⟩ := Option.bind_eq_some_iff.mp rest
    cases Option.some.inj rest
    exact ⟨parsed, by simpa [guard] using txOK, fileOK⟩
  · rintro ⟨readOK, valid, fileOK⟩
    simp [decodeFile, readOK, valid, fileOK]

theorem authenticated (ok : decodeFile raw = some (p, f)) :
    raw = p.encode ∧
    (∃ roots io, Boundary (endpoints p.output) roots io ∧ io = commitment tx roots) ∧
    p.joint = DirectFile.header ++ (DirectFile.codec 3 DirectFile.live DirectFile.valid22).encode f ∧
    f.main.1.val = 22 ∧ f.witnessCommitment.val.1.val = 471 := by
  obtain ⟨a, b, c⟩ := decoded.mp ok
  exact ⟨(canonical.mp a).2, (Fresh24.Transaction.check_iff ..).mp b, live_file.mp c⟩

theorem pins (ok : decodeFile raw = some (p, f)) :
    raw.take envelope.length = envelope ∧
    p.joint.take 5 = schedule.header := by
  obtain ⟨same, _, inner, _⟩ := authenticated ok
  rw [same, encode, List.append_assoc, List.take_left, inner, List.take_left' (by rfl)]
  exact ⟨rfl, rfl⟩

theorem terminal (d : Setup) (a : Seed) (ok : decodeFile raw = some (p, f)) :
    check (registry d).tx
      (W22.Public.endpoints ((registry d).direct a) ((registry d).shape a)
        (DirectReplay.output d a p.output)) = true := by
  change check tx (Ledger.endpoints (registry d) (fun c => asRun c (job d c) (p.output c))) = true
  rw [original_outputs]
  exact (decoded.mp ok).2.1

end Packet

structure Decoded where
  packet : Packet
  file : Packet.File
  rounds : file.main.1.val = 22

namespace Decoded

def read (raw : PieceWire.Bytes) : Option Decoded :=
  match found : Packet.decodeFile raw with
  | none => none
  | some (p, f) => some ⟨p, f, (Packet.authenticated found).2.2.2.1⟩

theorem sound {raw : PieceWire.Bytes} {s : Decoded} (ok : read raw = some s) :
    Packet.decodeFile raw = some (s.packet, s.file) := by
  unfold read at ok
  split at ok
  · contradiction
  · cases Option.some.inj ok
    assumption

variable (s : Decoded)

def replay (key : CompressedTranscript.Key) (params : Fin 3 → CompressedPrefix.State) :=
  DirectFile.replay key params s.packet.state s.file

def registered (d : Setup) (seed : Seed) (key : CompressedTranscript.Key) :=
  s.replay key (fun c => parameterWords c (job d c).native seed)

theorem registered_eq (d : Setup) (seed : Seed) (key : CompressedTranscript.Key) :
    s.registered d seed key = DirectFile.replay key
      (fun i => (((registry d).direct seed).circuits.lane i).scheme.key) s.packet.state s.file := by
  change s.replay key _ = s.replay key _
  apply congrArg (s.replay key)
  funext i
  exact ((job d i).parameter_key seed).symm

def extWord (x : Fq2 Memory.fieldModulus 2) : Ext := ⟨Fq.ofNat x.re.val, Fq.ofNat x.im.val⟩

def claim (x : DirectReplay.Draws) : NightstreamFPrime.Spec.Compression.Akita.Replay.Statement where
  commitment := ⟨s.file.witnessCommitment.val.2.val.toArray⟩
  point := Array.ofFn fun i => extWord (x.main i)
  value := #[extWord s.file.witnessValue]

def opening : ByteArray := ⟨s.file.opening.2.val.toArray⟩

def publication (r : DirectFile.Replay) (x : DirectReplay.Draws) :=
  W22.Registered.publicInput ⟨r.session.toArray⟩ (s.claim x)

def draws (r : DirectFile.Replay) : Option DirectReplay.Draws := do
  let [u, v] := r.fresh | none
  guard (u.alpha.length = 21 ∧ u.rho.length = 21 ∧ v.alpha.length = 20 ∧
    v.rho.length = 20 ∧ r.rho.length = 22)
  return DirectReplay.ofAnswers fun j k =>
    match j.val with
    | 0 => u.alpha.getD k 0
    | 1 => u.gamma
    | 2 => u.beta
    | 24 => v.alpha.getD k 0
    | 25 => v.gamma
    | 26 => v.beta
    | 47 => r.omega
    | 48 => r.mu
    | i => if i < 24 then u.rho.getD (i - 3) 0 else
        if i < 47 then v.rho.getD (i - 27) 0 else r.rho.getD (i - 49) 0

def openingOK (r : DirectFile.Replay) (x : DirectReplay.Draws) : Bool :=
  match verifyProof (s.publication r x) s.opening with
  | .verdict .accept => true
  | _ => false

theorem opening_iff (r : DirectFile.Replay) (x : DirectReplay.Draws) :
    s.openingOK r x = true ↔ verifyProof (s.publication r x) s.opening = .verdict .accept := by
  unfold openingOK
  split <;> simp_all

end Decoded

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Packet.decoded
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Packet.authenticated
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Packet.pins
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Packet.terminal
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Decoded.sound
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Decoded.registered_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Decoded.opening_iff
