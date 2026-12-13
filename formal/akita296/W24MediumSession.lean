import W24MediumRunWords
import W24MediumTranscript
import W24MediumPrefix

set_option autoImplicit false
set_option maxRecDepth 1500
set_option synthInstance.maxSize 512
set_option maxHeartbeats 440000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {l : Ledger} {raw other : ByteArray}

theorem transcript_eq (e : Entry l) (a : Body raw) (b : Body other)
    (same : a.beforeOpening = b.beforeOpening) :
    transcript (runWords l e) a = transcript (runWords l e) b := by
  obtain ⟨fresh, named, witness, main, value⟩ := prefix_fields a b same
  simp only [transcript, fresh, named, witness, main, value]

def openingInput (schedule : Factored.Small.Ideal.Schedule) (a : Body raw)
    (d : Pieces.V2.Linked.Draws) (words : Root) : Public :=
  { layout := layout24 schedule.zMax schedule.rice
    plan := schedule.plan
    session := sessionBytes words
    descriptor := schedule.descriptor
    groups := #[openingGroup a.witness.payload (List.ofFn d.main) a.value]
    slot := offloadSlot
    setupRows := verifierRows
    seed := Replay.Setup.sampleSeed
    root := schedule.root }

def publicInput (schedule : Factored.Small.Ideal.Schedule) (e : Entry l) (a : Body raw) : Public :=
  let data := transcript (runWords l e) a
  openingInput schedule a data.1 data.2

noncomputable section

private def HasWords (e : Entry l) (pre : List UInt8) (out : Root) : Prop :=
  ∃ bytes, ∃ a : Body bytes, a.beforeOpening = pre ∧
    (transcript (runWords l e) a).2 = out

/-- For a prefix produced by a Medium body, return its native session independently of the
opening suffix and supplied draws. Return zero if no body has this prefix. -/
def session (e : Entry l) (pre : List UInt8) (_ : Pieces.V2.Linked.Draws) : Root := by
  classical
  exact if h : ∃ out, HasWords e pre out then h.choose else fun _ => 0

theorem session_eq (e : Entry l) (a : Body raw) (d : Pieces.V2.Linked.Draws) :
    session e a.beforeOpening d = (transcript (runWords l e) a).2 := by
  have h : ∃ out, HasWords e a.beforeOpening out := ⟨_, raw, a, rfl, rfl⟩
  unfold session
  rw [dite_eq_left h]
  obtain ⟨_, b, same, value⟩ := h.choose_spec
  exact value.symm.trans (congrArg Prod.snd (transcript_eq e b a same))

def bindSession (r : Registration l) : Registration l :=
  { r with session := session }

def replayInput (r : Registration l) (e : Entry l) (a : Body raw) :
    Pieces.V2.Linked.Verifier.Packet (bindSession r).protocol := ⟨e, raw, a⟩

private theorem opening_eq {Id : Type} {cfg : Pieces.V2.Linked.Verifier.Protocol Id}
    (x : Pieces.V2.Linked.Verifier.Packet cfg) (d : Pieces.V2.Linked.Draws)
    (y : W24Link.Coupling.Y) (a : Body raw) (words : Root)
    (commitment : a.witness.payload = x.body.witness.payload)
    (scalar : a.value = x.body.value)
    (bound : words = cfg.session x.entry x.body.beforeOpening d) :
    openingInput (cfg.schedule x.entry) a d words =
      { (x.job d).publicFor Keccak.sha3_256 y with sponge := Duplex.empty } := by
  simp only [openingInput, Short.Job.publicFor, Pieces.V2.Linked.Verifier.Packet.job,
    commitment, scalar, bound]

private theorem bound_schedule (r : Registration l) (e : Entry l) :
    (bindSession r).protocol.schedule e = r.schedule := by
  cases r
  rfl

private theorem bound_session (r : Registration l) (e : Entry l) (pre : List UInt8)
    (d : Pieces.V2.Linked.Draws) :
    (bindSession r).protocol.session e pre d = session e pre d := by
  simp only [Registration.protocol, bindSession]
  exact Eq.refl _

theorem public_eq (r : Registration l) (e : Entry l) (a : Body raw)
    (y : W24Link.Coupling.Y) :
    let x := replayInput r e a
    let d := (transcript (runWords l e) a).1
    publicInput r.schedule e a =
      { (x.job d).publicFor Keccak.sha3_256 y with sponge := Duplex.empty } := by
  intro x d
  unfold publicInput
  rw [← bound_schedule r x.entry]
  refine opening_eq x d y a (transcript (runWords l e) a).2 rfl rfl ?_
  rw [bound_session]
  exact (session_eq e a d).symm

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.transcript_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.session_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.public_eq
