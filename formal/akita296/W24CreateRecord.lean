import W24CreateNativeChecks
import W24EventCountReplay
import W24TimelineWidth
import W24TimelineCapture

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer (step step_kept)
open W24Link

private abbrev Cursor := Array UInt64 × ℕ × ByteArray

private theorem loop_size (xs : List ℕ) (start : Cursor)
    (next : ℕ → Cursor → Id (ForInStep Cursor))
    (push : ∀ i s, ∃ t : Cursor, next i s = .yield t ∧ t.2.2.size = s.2.2.size + 1) :
    (forIn xs start next : Id Cursor).2.2.size = start.2.2.size + xs.length := by
  induction xs generalizing start with
  | nil => rfl
  | cons i tail ih =>
    obtain ⟨t, eq, len⟩ := push i start
    rw [List.forIn_cons, eq]
    change (forIn tail t next : Id Cursor).2.2.size = _
    rw [ih, len, List.length_cons]
    omega

private theorem squeezed_size (d : Duplex) (n : ℕ) :
    (d.squeezed n).1.size = n := by
  simp only [Duplex.squeezed, Std.Legacy.Range.forIn_eq_forIn_range', bind, pure, Id.run]
  rw [loop_size]
  · rw [List.length_range']
    simp [Std.Legacy.Range.size]
    rfl
  · intro i s
    split <;> exact ⟨_, rfl, ByteArray.size_push⟩

private theorem squeeze_size (d : Duplex) (n : ℕ) (concrete : d.ideal = none) :
    (d.squeeze n).1.size = n := by
  unfold Duplex.squeeze
  split
  · subst n
    rfl
  · rw [concrete]
    exact squeezed_size d n

private def requestSponge (ms : Array Message) (s : Replayer) : Op → Duplex
  | .work .. => s.sponge.absorb (le64 (Work.nonce ms s))
  | _ => s.sponge

private def reply (ms : Array Message) (s : Replayer) (op : Op) : ByteArray :=
  ((requestSponge ms s op).squeeze (Timeline.requestSize op)).1

private theorem reply_size (ms : Array Message) (s : Replayer) (op : Op)
    (concrete : s.sponge.ideal = none) : (reply ms s op).size = Timeline.requestSize op := by
  apply squeeze_size
  cases op <;> first | exact concrete | exact (Duplex.absorb_ideal _ _).trans concrete

variable (pub : Public) (proof : ByteArray) (ms : Array Message)

/-- Record a full schedule of replies. Entries after a stop only fill unused timeline slots. -/
def record : List (Op × ℕ) → Replayer → List ByteArray
  | [], _ => []
  | x :: xs, s =>
    let next := ((step pub proof ms x.2 x.1).run.run s).2
    let rest := record xs next
    if Timeline.charge x.1 = 1 then reply ms s x.1 :: rest else rest

theorem record_sizes (ops : List (Op × ℕ)) (s : Replayer) (concrete : s.sponge.ideal = none) :
    (record pub proof ms ops s).map ByteArray.size =
      ((ops.map Prod.fst).filter (fun op => decide (Timeline.charge op = 1))).map
        Timeline.requestSize := by
  induction ops generalizing s with
  | nil => rfl
  | cons x xs ih =>
    have kept := (step_kept pub proof ms x.2 x.1 s).symm.trans concrete
    by_cases h : Timeline.charge x.1 = 1 <;>
      simp [record, h, reply_size ms s x.1 concrete, ih _ kept]

private theorem squeeze_eq {s d : Duplex} {y : Coupling.Y} {n : ℕ}
    (concrete : s.ideal = none) (ideal : d.ideal = some (Timeline.answer y))
    (answers : Timeline.atIndex y (Timeline.count d.events) = (s.squeeze n).1) :
    (s.squeeze n).1 = (d.squeeze n).1 := by
  by_cases zero : n = 0
  · simp only [Duplex.squeeze, zero, ite_true]
  have len := squeeze_size s n concrete
  conv_rhs => rw [Duplex.squeeze, ite_eq_right zero, ideal]
  change _ = Timeline.answer y d.events n
  simp only [Timeline.answer, answers, len, ite_true]

private theorem at_step (s t : Replayer) (y : Coupling.Y) (op : Op)
    (concrete : s.sponge.ideal = none) (ideal : t.sponge.ideal = some (Timeline.answer y))
    (head : Timeline.charge op = 1 →
      Timeline.atIndex y (Timeline.count t.sponge.events) = reply ms s op) :
    AtStep s t.sponge ms op := by
  cases op with
  | work site level bits =>
    intro _ m nonce canonical found data _
    apply squeeze_eq ((Duplex.absorb_ideal _ _).trans concrete) ((Duplex.absorb_ideal _ _).trans ideal)
    rw [Duplex.absorb_events, Timeline.count]
    simpa only [reply, requestSponge, Work.nonce, found, data, Timeline.requestSize] using head rfl
  | challenge | squeeze => exact squeeze_eq concrete ideal (head rfl)
  | _ => trivial

private theorem charge_eq (op : Op)
    (pos : ∀ site level bits, op = .work site level bits → bits ≠ 0) :
    Timeline.chargeActual op = Timeline.charge op := by
  cases op with
  | work site level bits =>
    cases bits with
    | zero => exact (pos site level 0 rfl rfl).elim
    | succ => rfl
  | _ => rfl

theorem record_along (ops : List (Op × ℕ)) (s t : Replayer) (y : Coupling.Y)
    (concrete : s.sponge.ideal = none)
    (pos : ∀ site level bits, Op.work site level bits ∈ ops.map Prod.fst → bits ≠ 0)
    (ideal : t.sponge.ideal = some (Timeline.answer y))
    (answers : ∀ n b, (record pub proof ms ops s)[n]? = some b →
      Timeline.atIndex y (Timeline.count t.sponge.events + n) = b) :
    Along pub proof ms ops s t := by
  induction ops generalizing s t with
  | nil => trivial
  | cons x xs ih =>
    simp only [List.map_cons, List.mem_cons] at pos
    rw [Along]
    refine ⟨at_step ms s t y x.1 concrete ideal ?_, ?_⟩
    · intro charged
      exact answers 0 _ (by simp only [record, charged, ite_true, List.getElem?_cons_zero])
    · intro u v su tv
      have keptS := (step_kept pub proof ms x.2 x.1 s).symm.trans concrete
      have keptT := (step_kept pub proof ms x.2 x.1 t).symm.trans ideal
      have advanced := Timeline.stepCount pub proof ms x.2 x.1 t (congrArg Prod.fst tv)
      rw [su] at keptS
      rw [tv] at keptT advanced
      rw [charge_eq x.1 (fun site level bits h => pos site level bits (.inl h.symm))] at advanced
      refine ih u v keptS (fun site level bits h => pos site level bits (.inr h)) keptT ?_
      intro n b found
      change Timeline.count v.sponge.events = _ at advanced
      rw [advanced, Nat.add_assoc]
      apply answers
      simp only [record, su]
      have cost : Timeline.charge x.1 = 0 ∨ Timeline.charge x.1 = 1 := by
        cases x.1 <;> simp [Timeline.charge]
      rcases cost with zero | one
      · simpa only [zero, Nat.zero_add, ite_false, Nat.zero_ne_one] using found
      · simpa only [one, Nat.add_comm 1 n, ite_true, List.getElem?_cons_succ] using found

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.record_sizes
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.record_along
