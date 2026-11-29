import NightstreamFPrime.Spec.Compression.Akita.Replay.Cells30

/-! The byte strings that the code absorbs for a stage, as an injective and a causal image of the
events of the sponge, for each stage table (Akita revision `d50f700`; ePrint 2026/1983, revision
of 2026-11-23, Section 10.3; `docs/akita-work/w20/design.md`, decisions D2 and D3;
`docs/akita-work/w22/key30-plan.md`, phase P5; `Replay/StageTrace.lean` and
`Replay/CausalTrace.lean` have the forms for `key20.aks`).

- `Stages.stageStart T pub k` is the index after the work of the stage `k - 1`,
  `Stages.inputs T … k` are the absorbed bytes of the reading operations from there up to and
  with the work of the stage `k`, and `Stages.traceAt T … k` is `inputs` as a trace of at most 5
  strings of at most 16384 bytes.
- `Stages.fits T k` is the check on the skeleton that the stage `k` has at most 5 messages, no
  payload of `z`, and at most 16384 absorbed bytes for each message. `Script.inputs_fit` and
  `Script.traceAt_inj`: with the check, the trace of a stage gives its byte strings.
- `Script.stage_alike` (pages give events): two proofs with the same `inputs` of each stage
  `j ≤ k` have alike states before the work of the stage `k` and the same events before its
  squeeze. `Script.stage_causal` (events give pages): two proofs with the same events before the
  squeeze of the work of the stage `k` have the same events and the same `inputs` of each stage
  `j ≤ k`.
- `fits30_table`: each stage of each row of `key30.aks` has the check `Stages.fits`.
- `pages_of_wireAddress`: two proofs with the same key of the stage `k` have the same pages
  `j ≤ k`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address wireAddress)

open Replayer

namespace Stages

variable (T : Stages)

/-- The index of the first operation of the stage `k`: the operation after the work of the stage
`k - 1`. -/
def stageStart (pub : Public) (k : ℕ) : ℕ := if k = 0 then 0 else T.stageIndex pub (k - 1) + 1

/-- The byte strings that the code absorbs for the stage `k`: the absorbed bytes of each reading
operation after the work of the stage `k - 1` up to and with the work of the stage `k`. -/
def inputs (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :
    List ByteArray :=
  inputsFrom proof messages
    ((pub.ops.zipIdx.toList.take (T.stageIndex pub k + 1)).drop (T.stageStart pub k))
    (readCount (pub.ops.zipIdx.toList.take (T.stageStart pub k)))

/-- The trace of the stage `k`: the byte strings `inputs … k`. -/
def traceAt (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :
    Extract.Trace 5 16384 :=
  traceOf 5 16384 (T.inputs pub proof messages k)

/-- The operations of the skeleton after the work of the stage `k - 1` up to and with the work of
the stage `k`. -/
def stageOps (k : ℕ) : List (Op × ℕ) :=
  (T.sk.take (T.work k + 1)).drop (if k = 0 then 0 else T.work (k - 1) + 1)

/-- The stage `k` has at most 5 messages, no payload of `z`, and each message has at most 16384
absorbed bytes. -/
def fits (k : ℕ) : Bool :=
  decide (((T.stageOps k).filter fun x => x.1.sends).length ≤ 5) &&
    (T.stageOps k).all fun x => !isBounded x.1 && decide (x.1.cap ≤ 16384)

theorem stageStart_succ (pub : Public) (k : ℕ) :
    T.stageStart pub (k + 1) = T.stageIndex pub k + 1 := by
  unfold stageStart
  rw [ite_eq_right (Nat.succ_ne_zero k), Nat.add_sub_cancel]

theorem stageStart_lt (pub : Public) {k : ℕ} (inside : k < T.n) :
    T.stageStart pub k = if k = 0 then 0 else T.work (k - 1) + 1 := by
  unfold stageStart
  by_cases zero : k = 0
  · rw [ite_eq_left zero, ite_eq_left zero]
  · rw [ite_eq_right zero, ite_eq_right zero, T.stageIndex_lt pub (by omega)]

end Stages

namespace Script

variable (M : Script) {pub : Public} {proof proof' : ByteArray}
  {messages messages' : Array Message}

theorem stageStart_le (pub : Public) {k : ℕ} (inside : k < M.n) :
    M.stageStart pub k ≤ M.stageIndex pub k := by
  rw [M.stageStart_lt pub inside, M.stageIndex_lt pub inside]
  by_cases zero : k = 0
  · rw [ite_eq_left zero]
    exact Nat.zero_le _
  · rw [ite_eq_right zero]
    have step := M.work_lt (j := k - 1) (k := k) (by omega) inside
    omega

/-- On a script of the schedule, the byte strings of a stage with the check `Stages.fits` fit
the caps of the trace: at most 5 strings of at most 16384 bytes. -/
theorem inputs_fit (erased : pub.ops.toList.map Op.erase = skeleton M.base) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) {k : ℕ} (inside : k < M.n)
    (fit : M.fits k = true) :
    (M.inputs pub proof messages k).length ≤ 5 ∧
      ∀ string ∈ M.inputs pub proof messages k, string.size ≤ 16384 := by
  unfold Stages.fits at fit
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Bool.not_eq_true'] at fit
  obtain ⟨count, each⟩ := fit
  have segment : ((pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)).drop
      (M.stageStart pub k)).map eraseAt = M.stageOps k := by
    rw [List.map_drop, take_erase erased, M.stageStart_lt pub inside, M.stageIndex_lt pub inside]
    rfl
  refine ⟨?_, ?_⟩
  · unfold Stages.inputs
    rw [length_inputsFrom]
    refine Nat.le_trans (readCount_le _) ?_
    rw [segment]
    exact count
  · unfold Stages.inputs
    have reads : ReadsFrom proof messages
        ((pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)).drop (M.stageStart pub k))
        (readCount (pub.ops.zipIdx.toList.take (M.stageStart pub k))) := by
      have whole := ReadsFrom.take _ 0 (M.stageIndex pub k + 1) (decode_from decoded)
      rw [take_cut pub.ops.zipIdx.toList
        (Nat.le_trans (M.stageStart_le pub inside) (Nat.le_succ _))] at whole
      have slice := ReadsFrom.append _ _ 0 whole
      rw [Nat.zero_add] at slice
      exact slice
    refine inputsFrom_fit 16384 _ _ reads fun x member => ?_
    have inside' : eraseAt x ∈ M.stageOps k := by
      rw [← segment]
      exact List.mem_map_of_mem member
    have ok := each (eraseAt x) inside'
    exact ⟨by rw [← isBounded_erase]; exact ok.1, by rw [← Op.cap_erase]; exact ok.2⟩

/-- On a script of the schedule, the trace of a stage with the check `Stages.fits` gives the
byte strings of the stage. -/
theorem traceAt_inj (erased : pub.ops.toList.map Op.erase = skeleton M.base) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest')) {k : ℕ} (inside : k < M.n)
    (fit : M.fits k = true)
    (same : M.traceAt pub proof messages k = M.traceAt pub proof' messages' k) :
    M.inputs pub proof messages k = M.inputs pub proof' messages' k := by
  obtain ⟨short, fits⟩ := M.inputs_fit erased decoded inside fit
  obtain ⟨short', fits'⟩ := M.inputs_fit erased decoded' inside fit
  exact traceOf_inj short short' fits fits' same

/-- Two proofs with the same byte strings of the stages `0 … k` absorb the same bytes up to and
with the work of the stage `k`. -/
theorem inputs_upto : ∀ {k : ℕ}, k < M.n →
    (∀ j ≤ k, M.inputs pub proof messages j = M.inputs pub proof' messages' j) →
    inputsFrom proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)) 0 =
      inputsFrom proof' messages' (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)) 0
  | 0, _, same => same 0 (Nat.le_refl 0)
  | k + 1, inside, same => by
      have before := inputs_upto (k := k) (by omega) fun j le => same j (Nat.le_succ_of_le le)
      have here := same (k + 1) (Nat.le_refl _)
      unfold Stages.inputs at here
      rw [Stages.stageStart_succ] at here
      rw [take_cut pub.ops.zipIdx.toList (Nat.succ_le_succ
          (M.stageIndex_mono pub (Nat.le_succ k) inside)),
        inputsFrom_append, inputsFrom_append, before, Nat.zero_add, here]

/-- Pages give events: two proofs with their decoded messages, with no stop before the work of
the stage `k` and with the same byte strings of the stages `0 … k`, have alike states before this
work and the same events before its squeeze. -/
theorem stage_alike {k : ℕ} (inside : k < M.n) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub proof' messages' (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (inputs : ∀ j ≤ k, M.inputs pub proof messages j = M.inputs pub proof' messages' j) :
    Alike (stateBefore pub proof messages pub.ops (M.stageIndex pub k))
        (stateBefore pub proof' messages' pub.ops (M.stageIndex pub k)) ∧
      M.eventsAt pub proof messages k = M.eventsAt pub proof' messages' k := by
  have upto := M.inputs_upto inside inputs
  rw [take_cut pub.ops.zipIdx.toList (Nat.le_succ (M.stageIndex pub k)), inputsFrom_append,
    inputsFrom_append] at upto
  obtain ⟨front, back⟩ := List.append_inj upto (by rw [length_inputsFrom, length_inputsFrom])
  rw [Nat.zero_add] at back
  have alike : Alike (stateBefore pub proof messages pub.ops (M.stageIndex pub k))
      (stateBefore pub proof' messages' pub.ops (M.stageIndex pub k)) :=
    run_alike_of_inputs pub proof proof' messages messages' _ _ _ (Alike.refl _) rfl ran ran'
      (Faithful.take _ 0 _ (decode_faithful decoded decoded')) front
  refine ⟨alike, ?_⟩
  unfold Stages.eventsAt
  rw [back, alike.1]

/-- Events give pages: two proofs with their decoded messages, with no stop before the work of
the stage `k` and with the same events before the squeeze of this work, have the same events
before the squeeze of the work of each stage `j ≤ k` and the same byte strings of each stage
`j ≤ k`. -/
theorem stage_causal {k : ℕ} (inside : k < M.n) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub proof' messages' (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (events : M.eventsAt pub proof messages k = M.eventsAt pub proof' messages' k) :
    ∀ j ≤ k, M.eventsAt pub proof messages j = M.eventsAt pub proof' messages' j ∧
      M.inputs pub proof messages j = M.inputs pub proof' messages' j := by
  obtain ⟨nonce, before⟩ := eventsBefore_parts (i := M.stageIndex pub k) events
  have faithful := decode_faithful decoded decoded'
  have front : inputsFrom proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k)) 0 =
      inputsFrom proof' messages' (pub.ops.zipIdx.toList.take (M.stageIndex pub k)) 0 :=
    run_inputs pub proof proof' messages messages' _ _ _ (Alike.refl _) rfl ran ran'
      (Faithful.take _ 0 _ faithful) ⟨[], [], before⟩
  have upto : inputsFrom proof messages
        (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)) 0 =
      inputsFrom proof' messages' (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)) 0 := by
    rw [take_cut pub.ops.zipIdx.toList (Nat.le_succ (M.stageIndex pub k)), inputsFrom_append,
      inputsFrom_append, front, Nat.zero_add, nonce]
  intro j le
  have below := M.stageIndex_mono pub le inside
  refine ⟨?_, inputsFrom_slice _
    (Nat.le_trans (M.stageStart_le pub (Nat.lt_of_le_of_lt le inside)) (Nat.le_succ _))
    (Nat.succ_le_succ below) upto⟩
  obtain ⟨ok, -, cut⟩ := stateBefore_le pub proof messages pub.ops below ran
  obtain ⟨ok', -, cut'⟩ := stateBefore_le pub proof' messages' pub.ops below ran'
  obtain ⟨U, grown⟩ := runFrom_suffix pub proof messages
    ((pub.ops.zipIdx.toList.take (M.stageIndex pub k)).drop (M.stageIndex pub j))
    (stateBefore pub proof messages pub.ops (M.stageIndex pub j))
  obtain ⟨U', grown'⟩ := runFrom_suffix pub proof' messages'
    ((pub.ops.zipIdx.toList.take (M.stageIndex pub k)).drop (M.stageIndex pub j))
    (stateBefore pub proof' messages' pub.ops (M.stageIndex pub j))
  rw [← cut] at grown
  rw [← cut'] at grown'
  have later : U ++ (stateBefore pub proof messages pub.ops (M.stageIndex pub j)).sponge.events =
      U' ++ (stateBefore pub proof' messages' pub.ops (M.stageIndex pub j)).sponge.events := by
    rw [← grown, ← grown']
    exact before
  have alike : Alike (stateBefore pub proof messages pub.ops (M.stageIndex pub j))
      (stateBefore pub proof' messages' pub.ops (M.stageIndex pub j)) :=
    run_alike pub proof proof' messages messages' _ _ _ (Alike.refl _) rfl ok ok'
      (Faithful.take _ 0 _ faithful) ⟨U, U', later⟩
  unfold Stages.eventsAt
  rw [alike.1, inputsFrom_slice _ (Nat.le_succ (M.stageIndex pub j)) (Nat.succ_le_succ below) upto]

end Script

/-- Each stage of each row of `key30.aks` has the check `Stages.fits` of its stage table. -/
theorem fits30_table {r : Key30.Row} (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    (stageTable30 r).fits k = true := by
  have fit := skeleton30_fits member inside
  unfold fits30 stageOps30 at fit
  unfold Stages.fits Stages.stageOps
  dsimp only [Stages.sk, stageTable30]
  rw [fit]

/-- Two proofs with the same key of the stage `k ≤ total` have the same pages `j ≤ k`. -/
theorem pages_of_wireAddress {Wire : Type} {proof other : ℕ → Wire} {total k : ℕ}
    (long : k ≤ total) (same : wireAddress proof total k = wireAddress other total k) :
    ∀ j ≤ k, proof j = other j := by
  intro j le
  cases j with
  | zero => exact congrArg Address.first same
  | succ j =>
      have at_ : ∀ pages : ℕ → Wire,
          (wireAddress pages total k).rest[j]? = some (pages (j + 1)) := fun pages => by
        show ((List.range (min k total)).map _)[j]? = _
        rw [List.getElem?_map, List.getElem?_range (by rw [Nat.min_eq_left long]; omega)]
        rfl
      have entry : (wireAddress proof total k).rest[j]? = (wireAddress other total k).rest[j]? := by
        rw [same]
      rw [at_, at_] at entry
      exact Option.some.inj entry

end NightstreamFPrime.Spec.Compression.Akita.Replay
