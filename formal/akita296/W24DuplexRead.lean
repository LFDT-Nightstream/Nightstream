import W24CreateRecord
import W24TimelineRecording

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (SqueezeInput SqueezeInputs)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link Work.Law

theorem request_bound (ms : Array Message) (s : Replayer) (op : Op) (h : DuplexBound s.sponge) :
    DuplexBound (requestSponge ms s op) := by
  cases op <;> first | exact h | exact h.absorb _

theorem request_concrete (ms : Array Message) (s : Replayer) (op : Op)
    (h : s.sponge.ideal = none) : (requestSponge ms s op).ideal = none := by
  cases op <;> first | exact h | exact (Duplex.absorb_ideal _ _).trans h

variable (pub : Public) (proof : ByteArray) (ms : Array Message)

private theorem label_at (ops : List (Op × ℕ)) (s : Replayer) (j : ℕ) (x : Op × ℕ)
    (found : ops[j]? = some x) (charged : Timeline.charge x.1 = 1) :
    let n := (((ops.take j).map Prod.fst).map Timeline.charge).sum
    (recordInputs pub proof ms ops s)[n]?.bind SqueezeInput.workNonce = workLabel pub ms x := by
  induction ops generalizing j s with
  | nil => simp at found
  | cons y ys ih =>
    cases j with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at found
      subst y
      simp [recordInputs, charged, snapshot]
    | succ j =>
      have later := ih (((step pub proof ms y.2 y.1).run.run s).2) j found
      simp only [List.take_succ_cons, List.map_cons, List.sum_cons, recordInputs]
      split
      · rename_i one
        rw [one, Nat.add_comm, List.getElem?_cons_succ]
        exact later
      · rename_i skipped
        have zero : Timeline.charge y.1 = 0 := by
          cases h : y.1 <;> simp [Timeline.charge, h] at skipped ⊢
        rw [zero, Nat.zero_add]
        exact later

private theorem nonce_bound (s : Replayer) (j : ℕ) (site : Site) (level bits : ℕ)
    (pos : bits ≠ 0) (small : bits + 7 ≤ 64)
    (ran : (((step pub proof ms j (.work site level bits)).run).run s).1 = .ok ()) :
    Work.nonce ms s < 2 ^ 64 := by
  cases found : ms[s.next]? with
  | none =>
    simp only [step, pos, ↓reduceIte, run_bind, run_message, found] at ran
    cases ran
  | some m =>
    cases data : m.data with
    | nonce n canonical =>
      simp only [step, pos, ↓reduceIte, run_bind, run_message, found, data] at ran
      split at ran
      · rename_i ok
        simp only [Work.nonce, found, data]
        exact ok.2.trans_le (Nat.pow_le_pow_right (by decide) small)
      · cases ran
    | _ => simp [Work.nonce, found, data]

def workNonce (qs : SqueezeInputs) : Option ℕ :=
  ((qs 0).bind SqueezeInput.workNonce).map Fin.val

theorem workNonce_at {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (Replay.replay pub pub.ops proof ms).1 = none) (i : Stage) :
    workNonce (atPage pub proof ms (stage i)) =
      some (Work.nonce ms (Work.state pub proof ms (Work.index (stage i)))) := by
  let k := Work.index (stage i)
  obtain ⟨pos, _, site, level, op⟩ := Work.workOp layout scripted (stage i)
    (by unfold stage; omega) (by unfold stage; omega)
  have width : Work.bits (stage i) + 7 ≤ 64 := by
    have all : ∀ b ∈ tierWork.flatten, b + 7 ≤ 64 := by decide +kernel
    have len : tierWork.flatten.length = 493 := by decide +kernel
    have hi : i.val < tierWork.flatten.length := len.symm ▸ i.isLt
    simp only [Work.bits, stage, Nat.add_sub_cancel_left, List.getD_eq_getElem _ _ hi]
    exact all _ (List.getElem_mem hi)
  obtain ⟨ran, step_ok⟩ := replay_step_ok pub proof ms replayed op
  have bound := nonce_bound pub proof ms _ _ _ _ _ (Nat.ne_of_gt pos) width step_ok
  have next := runFrom_next pub proof ms _ _ ran
  have here : pub.ops.zipIdx.toList[k]? = some (.work site level (Work.bits (stage i)), k) := by
    rw [Array.toList_zipIdx, List.getElem?_zipIdx, Array.getElem?_toList, Nat.zero_add, op]
    rfl
  have label := label_at (concreteChannel pub) proof ms pub.ops.zipIdx.toList
    (channelStart (concreteChannel pub)) k _ here rfl
  have off := Timeline.squeezeOffset layout scripted i 0 (Or.inl (by decide))
  simp only [Nat.add_zero, ← List.map_take, List.map_map, Function.comp_def,
    Timeline.erase_charge] at off
  dsimp only at label
  rw [List.map_take, Timeline.script_zip, off] at label
  rw [at_stage, workNonce, block, ite_eq_left (Or.inl (by decide))]
  change (inputs pub proof ms)[Timeline.offset i]?.bind SqueezeInput.workNonce = _ at label
  rw [Fin.val_zero, Nat.add_zero, label]
  change (some (Fin.ofNat (2 ^ 64) (Work.nonce ms {channelStart (concreteChannel pub) with
    next := ((pub.ops.zipIdx.toList.take k).filter (·.1.reads)).length}))).map Fin.val = _
  have same : (Work.state pub proof ms k).next =
      ((pub.ops.zipIdx.toList.take k).filter (·.1.reads)).length := by
    exact next.trans (Nat.zero_add _)
  have eq : Work.nonce ms {channelStart (concreteChannel pub) with
      next := ((pub.ops.zipIdx.toList.take k).filter (·.1.reads)).length} =
      Work.nonce ms (Work.state pub proof ms k) := by
    unfold Work.nonce
    rw [same]
  rw [eq]
  exact congrArg some (Nat.mod_eq_of_lt bound)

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
        exact congrArg some (read_snapshot _ _ (request_bound _ _ _ bound) (request_concrete _ _ _ concrete) _)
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

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.workNonce_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.recordInputs_read
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.answers_record
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses
