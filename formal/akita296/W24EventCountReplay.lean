import W24EventCount
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def chargeActual : Op → ℕ
  | .work _ _ 0 => 0
  | op => charge op

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

private def SameCount (a b : Duplex) := count a.events = count b.events

private theorem samePath : Replayer.Path SameCount := ⟨fun _ => rfl, fun x y => Eq.trans x y⟩

private theorem noDraw (i : ℕ) (op : Op) (quiet : charge op = 0) :
    Replayer.Moves SameCount (step pub proof messages i op) := by
  have counted (bytes : ByteArray) : Replayer.Moves SameCount (absorb bytes) := by
    intro s
    unfold SameCount
    rw [run_absorb]
    simp only [Duplex.absorb_events, count]
  cases op <;> try (simp [charge] at quiet; done)
  all_goals
    simp only [step]
    try first
    | refine moves_bind samePath (moves_value samePath _ _ _) (fun _ =>
        moves_bind samePath (counted _) (fun _ => ?_))
    | refine moves_bind samePath (moves_message samePath _ _) (fun _ =>
        moves_bind samePath (counted _) (fun _ => ?_))
    replay_moves_step samePath <;> exact counted _

theorem stepCount (i : ℕ) (op : Op) (s : Replayer)
    (ok : (((step pub proof messages i op).run).run s).1 = .ok ()) :
    count (((step pub proof messages i op).run).run s).2.sponge.events =
      count s.sponge.events + chargeActual op := by
  by_cases draw : isDraw op = true
  · have one : chargeActual op = 1 := by cases op <;> first | rfl | cases draw
    rw [step_draw pub proof messages i op draw s, Duplex.squeeze_events, one]
    rfl
  by_cases work : ∃ site level bits, op = .work site level bits
  · obtain ⟨site, level, bits, rfl⟩ := work
    cases bits with
    | zero => rfl
    | succ bits =>
      obtain ⟨_, _, sponge⟩ := step_work pub proof messages i site level (bits + 1) s
        (Nat.succ_ne_zero _) ok
      rw [sponge, Duplex.squeeze_events, Duplex.absorb_events]
      rfl
  have zero : charge op = 0 ∧ chargeActual op = 0 := by
    cases op <;> first | exact ⟨rfl, rfl⟩ | (simp [isDraw] at draw; done) | exact (work ⟨_, _, _, rfl⟩).elim
  rw [zero.2, Nat.add_zero]
  exact (noDraw pub proof messages i op zero.1 s).symm

theorem runCount (ops : List (Op × ℕ)) (s : Replayer)
    (ok : (runFrom pub proof messages ops s).1 = .ok ()) :
    count (runFrom pub proof messages ops s).2.sponge.events =
      count s.sponge.events + ((ops.map Prod.fst).map chargeActual).sum := by
  induction ops generalizing s with
  | nil => rfl
  | cons op ops ih =>
    obtain ⟨stepped, rest⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ok
    rw [runFrom_cons_snd pub proof messages _ _ _ stepped, ih _ rest,
      stepCount pub proof messages _ _ _ stepped, Nat.add_assoc]
    simp only [List.map_cons, List.sum_cons]

theorem stateCountActual (replayed : (replay pub pub.ops proof messages).1 = none) (k : ℕ) :
    (Work.state pub proof messages k).sponge.ideal = pub.sponge.ideal ∧
    count (Work.state pub proof messages k).sponge.events =
      count pub.sponge.events + ((pub.ops.toList.take k).map chargeActual).sum := by
  refine ⟨stateBefore_ideal pub proof messages pub.ops k, ?_⟩
  have ok := runFrom_take_ok pub proof messages _ k _
    ((replay_none_iff pub pub.ops proof messages).mp replayed)
  unfold Work.state stateBefore
  rw [runCount pub proof messages _ _ ok, List.map_take]
  simp only [channelStart, channel, Duplex.absorb_events, count, Array.toList_zipIdx,
    List.zipIdx_map_fst]

theorem stateCount (empty : pub.sponge.events = [])
    (replayed : (replay pub pub.ops proof messages).1 = none)
    (positive : ∀ site level bits, Op.work site level bits ∈ pub.ops.toList → bits ≠ 0)
    (k : ℕ) :
    (Work.state pub proof messages k).sponge.ideal = pub.sponge.ideal ∧
    count (Work.state pub proof messages k).sponge.events =
      (((pub.ops.toList.map Op.erase).take k).map charge).sum := by
  obtain ⟨kept, actual⟩ := stateCountActual pub proof messages replayed k
  refine ⟨kept, ?_⟩
  rw [actual, empty, count, Nat.zero_add, ← List.map_take, List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro op mem
  rw [Function.comp_apply, erase_charge]
  cases op with
  | work site level bits =>
    have nz := positive site level bits (List.mem_of_mem_take mem)
    cases bits with
    | zero => exact (nz rfl).elim
    | succ bits => rfl
  | _ => rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.stepCount
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.runCount
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.stateCountActual
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.stateCount

end ProtogaLattice.Akita.Fresh24.W24Link.Timeline
