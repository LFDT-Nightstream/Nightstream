import W24CreateRunWords
import W24CreateOpeningInput
import W24CreateTranscript
import W24CreatePrefix

set_option autoImplicit false
set_option maxRecDepth 1500
set_option synthInstance.maxSize 512
set_option maxHeartbeats 440000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {l : Ledger} {raw other : ByteArray}

theorem transcript_eq (e : Entry l) (a : Body raw) (b : Body other)
    (same : a.beforeOpening .compact = b.beforeOpening .compact) :
    transcript (runWords l e) a = transcript (runWords l e) b := by
  obtain ⟨fresh, named, witness, main, value⟩ := prefix_fields a b same
  simp only [transcript, fresh, named, witness, main, value]

def publicInput (schedule : Schedule) (e : Entry l) (a : Body raw) : Public :=
  let data := transcript (runWords l e) a
  openingInput schedule a data.1 data.2

noncomputable section

private def HasWords (e : Entry l) (pre : List UInt8) (out : Root) : Prop :=
  ∃ bytes, ∃ a : Body bytes, a.beforeOpening .compact = pre ∧
    (transcript (runWords l e) a).2 = out

/-- The ideal protocol indexes sessions by the bytes preceding the Akita opening.
The session uses the native transcript and is independent of the opening suffix. -/
def session (e : Entry l) (pre : List UInt8) (_ : DirectBytes.Draws) : Root := by
  classical
  exact if h : ∃ out, HasWords e pre out then h.choose else fun _ => 0

theorem session_eq (e : Entry l) (a : Body raw) (d : DirectBytes.Draws) :
    session e (a.beforeOpening .compact) d = (transcript (runWords l e) a).2 := by
  have h : ∃ out, HasWords e (a.beforeOpening .compact) out := ⟨_, raw, a, rfl, rfl⟩
  unfold session
  rw [dite_eq_left h]
  obtain ⟨_, b, same, value⟩ := h.choose_spec
  exact value.symm.trans (congrArg Prod.snd (transcript_eq e b a same))

def bindSession (r : Registration l) : Registration l :=
  { r with session := session }

def replayInput (r : Registration l) (e : Entry l) (a : Body raw) :
    Raw.Input (bindSession r).protocol := ⟨e, raw, a⟩

private theorem bound_schedule (r : Registration l) (e : Entry l) :
    (bindSession r).protocol.schedule e = r.schedule := by
  cases r
  rfl

private theorem bound_session (r : Registration l) (e : Entry l) (pre : List UInt8)
    (d : DirectBytes.Draws) :
    (bindSession r).protocol.session e pre d = session e pre d := by
  simp only [Registration.protocol, bindSession]
  exact Eq.refl _

theorem public_eq (r : Registration l) (e : Entry l) (a : Body raw)
    (y : W24Link.Coupling.Y) :
    let x := replayInput r e a
    let d := (transcript (runWords l e) a).1
    publicInput r.schedule e a =
      { x.publicFor d y with sponge := Duplex.empty, digest := Keccak.sha3_256 } := by
  intro x d
  unfold publicInput
  rw [← bound_schedule r x.entry]
  refine openingInput_eq_publicFor x d y a _ rfl rfl ?_
  rw [bound_session]
  exact (session_eq e a d).symm

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.transcript_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.openingInput_eq_publicFor
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.session_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.public_eq
