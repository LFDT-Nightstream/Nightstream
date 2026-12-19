import Fresh24Grinding
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace

/-! W24 Fiat–Shamir pages. Adapted from SuperNeo #296 `Replay.CausalTrace.inputs_upto`
and `stage_alike`, `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev workIndices (ops : List Op) : List ℕ :=
  (ops.zipIdx.filter fun x => isWorkOp x.1).map (·.2)

def stageCuts : List ℕ := workIndices (skeleton (layout24 0 0))

theorem stageCount : stageCuts.length = 493 := by decide +kernel

def stageCut (k : ℕ) : ℕ := stageCuts.getD k 0

private theorem ordered (ops : List Op) : (workIndices ops).Pairwise (· < ·) := by
  have sorted : ops.zipIdx.Pairwise (fun x y => x.2 < y.2) := by
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj hij
    simpa only [List.getElem_zipIdx, Nat.zero_add] using hij
  exact List.pairwise_map.mpr (sorted.filter _)

private theorem cut_succ {k : ℕ} (inside : k + 1 < 493) : stageCut k < stageCut (k + 1) := by
  have left : k < stageCuts.length := by rw [stageCount]; omega
  have right : k + 1 < stageCuts.length := stageCount ▸ inside
  unfold stageCut
  rw [List.getD_eq_getElem _ _ left, List.getD_eq_getElem _ _ right]
  exact List.Pairwise.rel_getElem_of_lt left right (ordered _) (Nat.lt_succ_self k)

theorem stageCut_lt {j k : ℕ} (lt : j < k) (inside : k < 493) : stageCut j < stageCut k := by
  induction k with
  | zero => omega
  | succ k ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.mp lt with lower | rfl
    · exact (ih lower (by omega)).trans (cut_succ inside)
    · exact cut_succ inside

theorem stageCut_work {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (scripted : script (layout24 zMax rice) plan = .ok ops) {k : ℕ} (inside : k < 493) :
    ∃ site level bits, ops[stageCut k]? = some (.work site level bits) ∧
      tierWork.flatten[k]? = some bits := by
  have era : ops.toList.map Op.erase = skeleton (layout24 0 0) := by rw [script_erase scripted]; rfl
  have same : workIndices ops.toList = stageCuts := (workIndices_erase ops.toList 0).symm.trans (by rw [era]; rfl)
  have bound : k < stageCuts.length := stageCount ▸ inside
  have at_ : (workIndices ops.toList)[k]? = some (stageCut k) := by
    rw [same, List.getElem?_eq_getElem bound, stageCut, List.getD_eq_getElem _ _ bound]
  obtain ⟨_, site, level, bits, work, cost⟩ := work_bits_at ops.toList 0 k (stageCut k) at_
  rw [grindingMatchesTierWork scripted] at cost
  exact ⟨site, level, bits, by simpa using work, cost⟩

private def startOp : ℕ → ℕ | 0 => 0 | k + 1 => stageCut k + 1

def stagePage (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) : List ByteArray :=
  inputsFrom proof messages ((pub.ops.zipIdx.toList.take (stageCut k + 1)).drop (startOp k))
    (readCount (pub.ops.zipIdx.toList.take (startOp k)))

def stageEvents (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) : List Duplex.Event :=
  (inputsFrom proof messages ((pub.ops.zipIdx.toList.take (stageCut k + 1)).drop (stageCut k))
      (readCount (pub.ops.zipIdx.toList.take (stageCut k)))).map Duplex.Event.absorb ++
    (stateBefore pub proof messages pub.ops (stageCut k)).sponge.events

variable {pub : Public} {proof other : ByteArray} {messages messages' : Array Message}

private theorem inputsThrough : ∀ {k : ℕ}, k < 493 →
    (∀ j ≤ k, stagePage pub proof messages j = stagePage pub other messages' j) →
    inputsFrom proof messages (pub.ops.zipIdx.toList.take (stageCut k + 1)) 0 =
      inputsFrom other messages' (pub.ops.zipIdx.toList.take (stageCut k + 1)) 0
  | 0, _, same => same 0 le_rfl
  | k + 1, inside, same => by
    have before := inputsThrough (k := k) (by omega) fun j le => same j (Nat.le_succ_of_le le)
    have here := same (k + 1) le_rfl
    unfold stagePage at here
    dsimp only [startOp] at here
    rw [take_cut pub.ops.zipIdx.toList (Nat.succ_le_succ (Nat.le_of_lt (cut_succ inside))),
      inputsFrom_append, inputsFrom_append, before, Nat.zero_add, here]

theorem prefixDeterminesStage {k : ℕ} (inside : k < 493)
    (left : ReadsFrom proof messages (pub.ops.zipIdx.toList.take (stageCut k)) 0)
    (right : ReadsFrom other messages' (pub.ops.zipIdx.toList.take (stageCut k)) 0)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageCut k)) (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub other messages' (pub.ops.zipIdx.toList.take (stageCut k)) (channelStart pub)).1 = .ok ())
    (same : ∀ j ≤ k, stagePage pub proof messages j = stagePage pub other messages' j) :
    Alike (stateBefore pub proof messages pub.ops (stageCut k)) (stateBefore pub other messages' pub.ops (stageCut k)) ∧
      stageEvents pub proof messages k = stageEvents pub other messages' k := by
  have upto := inputsThrough inside same
  rw [take_cut pub.ops.zipIdx.toList (Nat.le_succ (stageCut k)), inputsFrom_append, inputsFrom_append] at upto
  obtain ⟨front, back⟩ := List.append_inj upto (by rw [length_inputsFrom, length_inputsFrom])
  rw [Nat.zero_add] at back
  have alike : Alike (stateBefore pub proof messages pub.ops (stageCut k))
      (stateBefore pub other messages' pub.ops (stageCut k)) :=
    run_alike_of_inputs pub proof other messages messages' _ _ _ (Alike.refl _) rfl ran ran'
      (faithful_of_reads _ _ _ _ _ _ (fun _ _ => parses_of_stores) left right) front
  refine ⟨alike, ?_⟩
  unfold stageEvents
  rw [back, alike.1]

private def stageOps (k : ℕ) : List (Op × ℕ) :=
  ((skeleton (layout24 0 0)).zipIdx.drop (startOp k)).take (stageCut k + 1 - startOp k)

private def fitsWire (k : ℕ) : Bool :=
  decide (((stageOps k).filter fun x => x.1.sends).length ≤ 5) &&
    (stageOps k).all fun x => !isBounded x.1 && decide (x.1.cap ≤ 20480)

set_option maxHeartbeats 3000000 in
private theorem fitsAll : (List.range 493).all fitsWire = true := by checkAkitaStageRanges

private theorem start_le_cut {k : ℕ} (inside : k < 493) : startOp k ≤ stageCut k := by
  cases k with
  | zero => exact Nat.zero_le _
  | succ k => exact cut_succ inside

private theorem pageFits {rest : ℕ} (erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0))
    (decoded : decode pub.ops proof = .ok (messages, rest)) {k : ℕ} (inside : k < 493) :
    (stagePage pub proof messages k).length ≤ 5 ∧
      ∀ string ∈ stagePage pub proof messages k, string.size ≤ 20480 := by
  have fit := List.all_eq_true.mp fitsAll k (List.mem_range.mpr inside)
  simp only [fitsWire, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Bool.not_eq_true'] at fit
  have segment : ((pub.ops.zipIdx.toList.take (stageCut k + 1)).drop (startOp k)).map eraseAt = stageOps k := by
    rw [List.map_drop, take_erase erased, List.drop_take]
    rfl
  refine ⟨?_, ?_⟩
  · unfold stagePage
    rw [length_inputsFrom]
    exact (readCount_le _).trans (segment ▸ fit.1)
  · unfold stagePage
    have whole := ReadsFrom.take _ 0 (stageCut k + 1) (decode_from decoded)
    rw [take_cut pub.ops.zipIdx.toList (Nat.le_trans (start_le_cut inside) (Nat.le_succ _))] at whole
    have slice := ReadsFrom.append _ _ 0 whole
    rw [Nat.zero_add] at slice
    refine inputsFrom_fit 20480 _ _ slice fun x member => ?_
    have member' : eraseAt x ∈ stageOps k := segment ▸ List.mem_map_of_mem member
    have ok := fit.2 (eraseAt x) member'
    exact ⟨by rw [← isBounded_erase]; exact ok.1, by rw [← Op.cap_erase]; exact ok.2⟩

def stageWire (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :=
  traceOf 5 20480 (stagePage pub proof messages k)

theorem stageWire_inj {rest rest' : ℕ} (erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0))
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops other = .ok (messages', rest')) {k : ℕ} (inside : k < 493)
    (same : stageWire pub proof messages k = stageWire pub other messages' k) :
    stagePage pub proof messages k = stagePage pub other messages' k :=
  let ⟨short, fits⟩ := pageFits erased decoded inside
  let ⟨short', fits'⟩ := pageFits erased decoded' inside
  traceOf_inj short short' fits fits' same

#audit_axioms ProtogaLattice.Akita.Fresh24.stageWire_inj

#audit_axioms ProtogaLattice.Akita.Fresh24.stageCut_work
#audit_axioms ProtogaLattice.Akita.Fresh24.prefixDeterminesStage

end ProtogaLattice.Akita.Fresh24
