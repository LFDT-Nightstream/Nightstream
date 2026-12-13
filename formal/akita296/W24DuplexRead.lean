import W24CreateRecord
import W24TimelineRecording

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (SqueezeInput SqueezeInputs)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer (step step_kept channelStart)
open W24Link Work.Law

theorem request_bound (ms : Array Message) (s : Replayer) (op : Op) (h : DuplexBound s.sponge) :
    DuplexBound (requestSponge ms s op) := by
  cases op <;> first | exact h | exact h.absorb _

theorem request_concrete (ms : Array Message) (s : Replayer) (op : Op)
    (h : s.sponge.ideal = none) : (requestSponge ms s op).ideal = none := by
  cases op <;> first | exact h | exact (Duplex.absorb_ideal _ _).trans h

variable (pub : Public) (proof : ByteArray) (ms : Array Message)

theorem recordInputs_read (ops : List (Op × ℕ)) (s : Replayer)
    (bound : DuplexBound s.sponge) (concrete : s.sponge.ideal = none) (n : ℕ) :
    let bs := record pub proof ms ops s
    (recordInputs pub proof ms ops s)[n]?.map
      (fun q => readInput q (bs[n]?.getD ByteArray.empty).size) = bs[n]? := by
  induction ops generalizing s n with
  | nil => simp [recordInputs, record]
  | cons x xs ih =>
    have later := ih _ (DuplexBound.step pub proof ms x.2 x.1 s bound)
      ((step_kept pub proof ms x.2 x.1 s).symm.trans concrete)
    simp only [recordInputs, record]
    split
    · cases n with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.map_some, Option.getD_some, reply_size _ _ _ concrete]
        exact congrArg some (read_snapshot _ (request_bound _ _ _ bound) (request_concrete _ _ _ concrete) _)
      | succ n => exact later n
    · exact later n

noncomputable section

def readAt (q : Option SqueezeInput) (n : ℕ) : ByteArray :=
  (q.map fun x => readInput x (Timeline.atIndex (Classical.arbitrary Coupling.Y) n).size).getD ByteArray.empty

def answers (qs : SqueezeInputs) : Coupling.Y :=
  fun i => Timeline.capture (fun n => readAt (qs (Fin.ofNat 3 (n - Timeline.offset i))) n) i

theorem answers_block (qs : List SqueezeInput) (i : Stage) :
    answers (block qs i) i = Timeline.capture (fun n => readAt qs[n]? n) i := by
  apply Timeline.capture_eq_at
  intro d hd
  have lt : d < 3 := by unfold Timeline.Valid at hd; omega
  unfold Timeline.Valid at hd
  rw [block, Nat.add_sub_cancel_left]
  simp only [Fin.ofNat, Nat.mod_eq_of_lt lt, ite_eq_left hd]

theorem answers_record (i : Stage) {zMax rice : ℕ}
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (concrete : pub.sponge = Duplex.empty) :
    let start := channelStart pub
    let steps := pub.ops.zipIdx.toList
    let qs := recordInputs pub proof ms steps start
    let bs := record pub proof ms steps start
    answers (block qs i) i = Timeline.capture (fun n => bs[n]?.getD ByteArray.empty) i := by
  let start := channelStart pub
  let steps := pub.ops.zipIdx.toList
  let bs := record pub proof ms steps start
  have clean : start.sponge.ideal = none := by
    simp only [start, channelStart, channel, Duplex.absorb_ideal, concrete]
    rfl
  have bound := DuplexBound.start pub (concrete.symm ▸ DuplexBound.empty)
  have sizes := record_sizes pub proof ms steps start clean
  unfold steps at sizes
  rw [Timeline.script_zip] at sizes
  dsimp only
  rw [answers_block]
  apply congrArg (fun t => Timeline.capture t i)
  funext n
  have eq := recordInputs_read pub proof ms steps start bound clean n
  change _ = bs[n]?.getD ByteArray.empty
  dsimp only at eq
  change (recordInputs pub proof ms steps start)[n]?.map
    (fun q => readInput q (bs[n]?.getD ByteArray.empty).size) = bs[n]? at eq
  unfold readAt
  cases h : bs[n]? with
  | none =>
    rw [h] at eq
    have missing := Option.map_eq_none_iff.mp eq
    rw [missing]
    rfl
  | some b =>
    have same := (Timeline.recorded_width layout scripted bs sizes n b h).2
    rw [h, Option.getD_some] at eq
    rw [same]
    exact congrArg (fun o : Option ByteArray => o.getD ByteArray.empty) eq

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.recordInputs_read
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.answers_record
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses
