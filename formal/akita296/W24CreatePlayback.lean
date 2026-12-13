import W24CreateRecord
import W24TimelineRecording

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 420000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Factored.Small.Ideal
open W24Link
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section
namespace Responses

variable (pub : Public) (proof : ByteArray)

private theorem record_sponge (ms : Array Message) (d : Duplex)
    (ops : List (Op × ℕ)) (s : Replayer) :
    record (pub.withSponge d) proof ms ops s = record pub proof ms ops s := by
  induction ops generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp only [record, step_withSponge, ih]

def tape : Coupling.Y :=
  let body := pub.sealed
  let bs := record body proof (Raw.Input.messages body proof) body.ops.zipIdx.toList
    (channelStart (body.withSponge Duplex.empty))
  Timeline.capture (fun i => bs[i]?.getD ByteArray.empty)

private theorem concrete (p : Public) :
    (channelStart (p.withSponge Duplex.empty)).sponge.ideal = none := by
  simp only [channelStart, channel, Duplex.absorb_ideal, Public.withSponge]
  rfl

private theorem initial (p : Public) (y : Coupling.Y) :
    let q := channelStart (p.withSponge (Timeline.sponge y))
    q.sponge.ideal = some (Timeline.answer y) ∧ Timeline.count q.sponge.events = 0 := by
  simp only [channelStart, channel, Duplex.absorb_events, Timeline.count,
    Duplex.absorb_ideal, Public.withSponge]
  exact ⟨rfl, rfl⟩

theorem tape_agrees {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice) :
    Agree (pub.withSponge (Timeline.sponge (tape pub proof))) proof := by
  intro _ ops scripted ms rest decoded
  let p := pub.sealed
  let y := tape pub proof
  have script_eq : script p.layout p.plan = .ok ops := scripted
  have eq : p.ops = ops := by rw [Public.ops, script_eq]
  subst ops
  have msgs : Raw.Input.messages p proof = ms := by
    rw [Raw.Input.messages, decoded]
  have shape : p.layout = layout24 zMax rice := layout
  have yes := initial p y
  change Along (p.withSponge (Timeline.sponge y)) proof ms p.ops.zipIdx.toList
    (channelStart (p.withSponge Duplex.empty)) (channelStart (p.withSponge (Timeline.sponge y)))
  refine record_along _ _ _ _ _ _ y (concrete p) ?_ yes.1 ?_
  · rw [Timeline.script_zip]
    exact Timeline.workPositive shape script_eq
  · rw [record_sponge, yes.2]
    simp only [Nat.zero_add]
    have sizes := record_sizes p proof ms p.ops.zipIdx.toList _ (concrete p)
    rw [Timeline.script_zip] at sizes
    have replay := Timeline.recorded shape script_eq _ sizes
    unfold y tape
    change ∀ n b, _ → Timeline.atIndex (Timeline.capture (fun i =>
      (record p proof (Raw.Input.messages p proof) p.ops.zipIdx.toList
       (channelStart (p.withSponge Duplex.empty)))[i]?.getD ByteArray.empty)) n = b
    rw [msgs]
    exact replay

end Responses

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def Opening.block (o : Opening l) (schedule : Schedule) : Padded.Block :=
  (PrefixLaw.expected o.challenges, Responses.tape (publicInput schedule o.packet.entry o.body)
    o.body.akita.payload)

/-- This table replays one submission. The same block is used at every address.
It depends on the submission and has no uniformity or independence guarantee. -/
def playback (schedule : Schedule) (l : Ledger) (raw : ByteArray) : Short.Oracle (Entry l) :=
  fun _ => ((readOpening l raw).map fun o => o.block schedule).getD (Classical.arbitrary _)

private theorem first_block {Id : Type} {cfg : Protocol Id} (x : Raw.Input cfg)
    (v : Padded.Block) : (Short.first x).run (fun _ => v) = v.1 := by
  funext i
  obtain ⟨_, _, read⟩ := Adaptive.Run.gather_reads (Short.header x)
    (fun i _ (w : Padded.Block) => w.1 i) (fun _ _ => (0, 0)) (fun _ => v) i
  exact read

private theorem second_block {Id : Type} {cfg : Protocol Id} (x : Raw.Input cfg)
    (d : DirectBytes.Draws) (v : Padded.Block) :
    (Short.second x d).run (fun _ => v) = v.2 := by
  funext i
  obtain ⟨_, _, read⟩ := Adaptive.Run.gather_reads (Short.suffix x d)
    (fun i _ (w : Padded.Block) => w.2 i) (fun _ => Classical.arbitrary _) (fun _ => v) i
  exact read

private theorem replay_sponge {Id : Type} {cfg : Protocol Id} (x : Raw.Input cfg)
    (d : DirectBytes.Draws) (y : Coupling.Y) :
    (x.publicFor d y).withDigest Keccak.sha3_256 =
      ({ x.publicFor d y with sponge := Duplex.empty, digest := Keccak.sha3_256 } : Public).withSponge
        (Timeline.sponge y) := by
  simp only [Public.withDigest, Public.withSponge, Raw.Input.publicFor, statementInput]

theorem playback_agrees (o : Opening l) (read : readOpening l raw = some o) :
    o.Agrees r (playback r.schedule l raw) := by
  have fs : playback r.schedule l raw = fun _ => o.block r.schedule := by
    unfold playback
    rw [read]
    rfl
  simp only [Opening.Agrees, fs, first_block, second_block, Opening.block, PrefixLaw.decode_expected,
    true_and]
  let pub := publicInput r.schedule o.packet.entry o.body
  let y := Responses.tape pub o.body.akita.payload
  have same : ((o.typed r).publicFor o.challenges y).withDigest Keccak.sha3_256 =
      pub.withSponge (Timeline.sponge y) := by
    unfold pub
    rw [public_eq r o.packet.entry o.body y]
    exact replay_sponge (o.typed r) o.challenges y
  rw [same]
  exact Responses.tape_agrees pub o.body.akita.payload
    (zMax := r.schedule.zMax) (rice := r.schedule.rice) rfl

theorem accepts_iff_playback :
    Accepts r raw ↔ ∃ p, checked l raw = some p ∧
      Short.ReadsBytes (bindSession r).protocol p (playback r.schedule l raw)
        (fun x => Short.tag (Keccak.sha3_256 x)) :=
  accepts_iff_reads r raw _ (playback_agrees r raw)

def FalseCreate : Prop :=
  Accepts r raw ∧ ∃ p : Raw.Packet (Entry l), checked l raw = some p ∧
    ¬ ExecutesCreate l.tx (endpoints l ⟨p.entry.claims, p.bytes⟩) (SmallRuns (r.statement p.entry).registered)

theorem falseCreate_iff :
    FalseCreate r raw ↔ Wire.Forgery (bindSession r) raw (playback r.schedule l raw)
      (fun x => Short.tag (Keccak.sha3_256 x)) := by
  rw [FalseCreate, accepts_iff_playback]
  constructor
  · rintro ⟨⟨p, hp, valid⟩, q, hq, bad⟩
    have eq := Option.some.inj (hq.symm.trans hp)
    subst q
    obtain ⟨parsed, inputs, tx⟩ := (Wire.checked_iff l raw p).mp hp
    refine ⟨p, parsed, inputs, tx, valid, ?_⟩
    rw [same_statement]
    exact bad
  · rintro ⟨p, parsed, inputs, tx, valid, bad⟩
    have hp := (Wire.checked_iff l raw p).mpr ⟨parsed, inputs, tx⟩
    rw [same_statement] at bad
    exact ⟨⟨p, hp, valid⟩, p, hp, bad⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.tape_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.playback_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.accepts_iff_playback
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.falseCreate_iff
