import W24MediumNativeChecks
import W24CreatePlayback

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 420000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
open Pieces.V2.Linked (Draws)
open Pieces.V2.Linked.Verifier (Oracle first second header suffix ReadsBytes)
open W24Link
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

namespace Recorded

variable {Id : Type} {cfg : Pieces.V2.Linked.Verifier.Protocol Id}
variable (x : Pieces.V2.Linked.Verifier.Packet cfg) (d : Draws) (y : Coupling.Y)

def oracle : Oracle Id := fun point =>
  let i : Fin 75 := Fin.ofNat 75 point.base.rest.length
  (Pieces.V2.Linked.Law.representative i (Pieces.V2.Linked.Law.expected d i), y)

private theorem header_length (i : Fin 75) (u : Pieces.V2.Linked.Law.Y) :
    (header x i u).base.rest.length = i.val := by
  simp only [header, Short.masked, Short.mapKey_length]
  exact rank _ (by omega)

theorem fields : (first x).run (oracle d y) = Pieces.V2.Linked.Law.expected d := by
  funext i
  obtain ⟨u, _, read⟩ := Adaptive.Run.gather_reads (header x)
    (fun i _ (v : Paired.Block) => Pieces.V2.Linked.Law.read i v.1) (fun _ _ => (0, 0))
    (oracle d y) i
  refine read.trans ?_
  have index : Fin.ofNat 75 (header x i u).base.rest.length = i := by
    rw [header_length]
    exact Fin.ext (Nat.mod_eq_of_lt i.isLt)
  simp only [oracle]
  rw [index, Pieces.V2.Linked.Law.read_representative]

theorem opening : (second x d).run (oracle d y) = y := by
  funext i
  obtain ⟨_, _, read⟩ := Adaptive.Run.gather_reads (suffix x d)
    (fun i _ (v : Paired.Block) => v.2 i) (fun _ => Classical.arbitrary _) (oracle d y) i
  exact read

end Recorded

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

/-- The replies depend on one decoded submission. They carry no independence or uniformity guarantee. -/
def playback (schedule : Schedule) (l : Ledger) (raw : ByteArray) : Oracle (Entry l) :=
  ((readOpening l raw).map fun o =>
    Recorded.oracle o.challenges (Wire.Native.Responses.tape (publicInput schedule o.packet.entry o.body)
      o.body.akita.payload)).getD (Classical.arbitrary _)

theorem playback_agrees (o : Opening l) (read : readOpening l raw = some o) :
    o.Agrees r (playback r.schedule l raw) := by
  let pub := publicInput r.schedule o.packet.entry o.body
  let y := Wire.Native.Responses.tape pub o.body.akita.payload
  have fs : playback r.schedule l raw = Recorded.oracle o.challenges y := by
    unfold playback
    rw [read]
    rfl
  simp only [Opening.Agrees, fs, Recorded.fields, Pieces.V2.Linked.Law.decode_expected,
    Recorded.opening, true_and]
  have same : ((o.typed r).job o.challenges).publicFor Keccak.sha3_256 y =
      pub.withSponge (Timeline.sponge y) := by
    unfold pub
    rw [public_eq r o.packet.entry o.body y]
    simp only [Opening.typed, Opening.challenges, Short.Job.publicFor, Public.withSponge]
  rw [same]
  exact Wire.Native.Responses.tape_agrees pub o.body.akita.payload
    (zMax := r.schedule.zMax) (rice := r.schedule.rice) rfl

theorem accepts_iff_recorded :
    Accepts r raw ↔ ∃ p, checked l raw = some p ∧
      ReadsBytes (bindSession r).protocol p (playback r.schedule l raw)
        (fun x => Short.tag (Keccak.sha3_256 x)) :=
  accepts_iff_reads r raw _ (playback_agrees r raw)

def FalseCreate : Prop :=
  Accepts r raw ∧ ∃ p : Raw.Packet (Entry l), checked l raw = some p ∧
    ¬ ExecutesCreate l.tx (endpoints l ⟨p.entry.claims, p.bytes⟩) (LinkedRuns (r.statement p.entry))

theorem falseCreate_iff :
    FalseCreate r raw ↔ Medium.Forgery (bindSession r) raw (playback r.schedule l raw)
      (fun x => Short.tag (Keccak.sha3_256 x)) := by
  rw [FalseCreate, accepts_iff_recorded]
  constructor
  · rintro ⟨⟨p, hp, valid⟩, q, hq, bad⟩
    have eq := Option.some.inj (hq.symm.trans hp)
    subst q
    obtain ⟨parsed, inputs, tx⟩ := (Medium.checked_iff l raw p).mp hp
    refine ⟨p, parsed, inputs, tx, valid, ?_⟩
    rw [same_statement]
    exact bad
  · rintro ⟨p, parsed, inputs, tx, valid, bad⟩
    have hp := (Medium.checked_iff l raw p).mpr ⟨parsed, inputs, tx⟩
    rw [same_statement] at bad
    exact ⟨⟨p, hp, valid⟩, p, hp, bad⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.playback_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.accepts_iff_recorded
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.falseCreate_iff
