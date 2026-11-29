import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundModel
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDigest

/-! The script facts of a stage table from the closed facts of its skeleton (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 8.2 `[KECCAK]` and Lemma 10.47;
`docs/akita-work/w22/key30-plan.md`, phase P2; `Replay/SoundModel.lean`, `Stages` and `Script`).

- `Stages.Closed T`: the facts of the stage table `T` that are computations on the skeleton of
  its layout and on the bits of the rule of the planner.
- `Stages.Closed.work_lt`, `work_mono`, `work_le_last`: the order of the works.
- `Stages.Closed.work_bits`, `bits_of_scripted`, `terminal_last`, `work_answer`, `stage_unique`,
  `digest_late` and `Stages.digest_causal`: the facts of `Script` that are not fields of
  `Closed`.
- `Stages.Closed.script`: the `Script` of a stage table with the closed facts.
  `Replay/Script30.lean` has the instance for `key30.aks`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Replayer

/-- A list of numbers of the length `n` is the list of its `n` entries. -/
theorem eq_map_getD {l : List ℕ} {n : ℕ} (length : l.length = n) :
    l = (List.range n).map fun k => l.getD k 0 := by
  subst length
  refine List.ext_getElem (by rw [List.length_map, List.length_range]) fun k below _ => ?_
  rw [List.getElem_map, List.getElem_range, List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem below, Option.getD_some]

namespace Stages

/-- The closed facts of a stage table: each layout of the schedule has the skeleton of `base`
(`shape`), the works of the skeleton are at the indices `work` (`works`), the rule of the planner
gives the bits `bits` (`planned`), the counts of the verifier, the terminal only as the last
operation (`free`), no work and no draw outside the stages (`quiet`, `start`, `quietLast`), and
no write of the digest of the last block of `t` after the work of the stage `tFirst` and of the
digest of the last block of `e` after the last work (`tHeld`, `eHeld`). -/
structure Closed (T : Stages) : Prop where
  positive : 0 < T.n
  late : T.tFirst < T.n
  shape : ∀ {L : Layout}, T.Fits L → skeleton L = skeleton T.base
  works : (T.sk.filter fun x => isWork x.1).map (·.2) = (List.range T.n).map T.work
  planned : ∀ {L : Layout}, T.Fits L → planBits L = (List.range T.n).map T.bits
  bits_ne_zero : ∀ {k : ℕ}, k < T.n → T.bits k ≠ 0
  askCount : Verifier.askCount T.sk false = T.n
  digestCount : Verifier.digestCount T.sk = 2
  free : ∀ {last : ℕ}, (skeleton T.base).length = last + 1 →
    ((skeleton T.base).take last).all (fun op => !op.isTerminal) = true
  quiet : ∀ {k : ℕ}, k + 1 < T.n →
    T.work k + 1 + T.drawCount k ≤ T.work (k + 1) ∧
      ∀ x ∈ (T.sk.take (T.work (k + 1))).drop (T.work k + 1 + T.drawCount k),
        isWork x.1 = false ∧ isDraw x.1 = false
  start : ∀ x ∈ T.sk.take (T.work 0), isWork x.1 = false ∧ isDraw x.1 = false
  quietLast : ∀ {k last : ℕ}, k + 1 = T.n → (skeleton T.base).length = last + 1 →
    T.work k + 1 + T.drawCount k ≤ last ∧
      ∀ x ∈ (T.sk.take last).drop (T.work k + 1 + T.drawCount k),
        isWork x.1 = false ∧ isDraw x.1 = false
  tHeld : ∀ {j last : ℕ}, j = T.tFirst → (skeleton T.base).length = last + 1 →
    frees ((T.sk.take last).drop (T.work j))
      [⟨T.depth - 1, "terminal_t_last_block_digest", none⟩] [] = true
  eHeld : ∀ {j last : ℕ}, j + 1 = T.n → (skeleton T.base).length = last + 1 →
    frees ((T.sk.take last).drop (T.work j))
      [⟨T.depth, "terminal.e_last_block_digest", none⟩] [] = true

/-- The digests in the state before the work of a stage are a function of the events. -/
theorem digest_causal (T : Stages) {pub : Public} {proof proof' : ByteArray}
    {messages messages' : Array Message} {events : List Duplex.Event} {k : ℕ}
    (stage : T.Stage pub events k proof messages)
    (stage' : T.Stage pub events k proof' messages') :
    T.tDigestAt pub proof messages k = T.tDigestAt pub proof' messages' k ∧
      T.eDigestAt pub proof messages k = T.eDigestAt pub proof' messages' k := by
  obtain ⟨-, ⟨rest, decoded⟩, ran, same⟩ := stage
  obtain ⟨-, ⟨rest', decoded'⟩, ran', same'⟩ := stage'
  have core := core_causal pub proof proof' messages messages' _ decoded decoded' ran ran'
    (eventsBefore_parts (i := T.stageIndex pub k) (same.trans same'.symm)).2
  have bytes : ∀ key,
      (stateBefore pub proof messages pub.ops (T.stageIndex pub k)).derived.bytes.get? key =
        (stateBefore pub proof' messages' pub.ops (T.stageIndex pub k)).derived.bytes.get? key :=
    fun key => congrFun (congrArg Core.bytes core) key
  refine ⟨?_, ?_⟩ <;>
    simp only [Stages.tDigestAt, Stages.eDigestAt, terminalMessagesIn, bytesIn, bytes]

namespace Closed

variable {T : Stages}

section Order

theorem work_lt (C : T.Closed) : ∀ {j k : ℕ}, j < k → k < T.n → T.work j < T.work k
  | _, 0, lt, _ => absurd lt (Nat.not_lt_zero _)
  | j, k + 1, lt, inside => by
      have step : T.work k < T.work (k + 1) := by
        have fit := (C.quiet inside).1
        omega
      rcases Nat.lt_or_ge j k with less | ge
      · exact Nat.lt_trans (work_lt C less (Nat.lt_of_succ_lt inside)) step
      · obtain rfl : j = k := Nat.le_antisymm (Nat.le_of_lt_succ lt) ge
        exact step

theorem work_mono (C : T.Closed) {j k : ℕ} (le : j ≤ k) (inside : k < T.n) :
    T.work j ≤ T.work k := by
  rcases Nat.lt_or_ge j k with less | ge
  · exact Nat.le_of_lt (C.work_lt less inside)
  · rw [Nat.le_antisymm le ge]

/-- The skeleton has an operation. -/
theorem exists_last (C : T.Closed) : ∃ last, (skeleton T.base).length = last + 1 := by
  refine Nat.exists_eq_succ_of_ne_zero fun zero => ?_
  have empty : T.sk = [] := by
    show (skeleton T.base).zipIdx = []
    rw [List.eq_nil_of_length_eq_zero zero]
    rfl
  have count := C.askCount
  rw [empty] at count
  exact Nat.ne_of_gt C.positive (show 0 = T.n from count).symm

/-- The work of each stage is before the last operation of the skeleton. -/
theorem work_le_last (C : T.Closed) {k last : ℕ} (inside : k < T.n)
    (size : (skeleton T.base).length = last + 1) : T.work k + 1 ≤ last := by
  have positive := C.positive
  have fit := (C.quietLast (k := T.n - 1) (by omega) size).1
  have le := C.work_mono (j := k) (k := T.n - 1) (by omega) (by omega)
  omega

end Order

section Scripts

/-- No work of a script of the schedule has zero bits. -/
theorem work_bits (C : T.Closed) {L : Layout} {plan : Array Run} {ops : Array Op} (fits : T.Fits L)
    (scripted : script L plan = .ok ops) :
    ∀ x ∈ ops.zipIdx.toList, ∀ site level, x.1 ≠ .work site level 0 := by
  intro x member site level work
  rw [Array.toList_zipIdx] at member
  have listed : x.1 ∈ ops.toList := List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp member)
  have zero : 0 ∈ ops.toList.flatMap Op.bits :=
    List.mem_flatMap.mpr ⟨x.1, listed, by rw [work]; exact List.mem_singleton.mpr rfl⟩
  rw [script_bits scripted, C.planned fits] at zero
  obtain ⟨k, listedK, same⟩ := List.mem_map.mp zero
  exact C.bits_ne_zero (List.mem_range.mp listedK) same

/-- Each script of the schedule has the work bits of the table. -/
theorem bits_of_scripted (C : T.Closed) {pub : Public} (fits : T.Fits pub.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops) : T.Bits pub := by
  intro k inside
  have listed : ((List.range T.n).map T.work)[k]? = some (T.work k) := by
    rw [List.getElem?_map, List.getElem?_range inside]
    rfl
  have found : (((skeleton pub.layout).zipIdx.filter fun x => isWork x.1).map (·.2))[k]? =
      some (T.work k) := by
    rw [C.shape fits]
    exact (congrArg (fun l : List ℕ => l[k]?) C.works).trans listed
  obtain ⟨site, level, bits, at_, entry⟩ := work_of_scripted scripted found
  rw [C.planned fits, List.getElem?_map, List.getElem?_range inside] at entry
  obtain rfl : T.bits k = bits := Option.some.inj entry
  exact ⟨site, level, by rw [T.stageIndex_lt pub inside]; exact at_⟩

/-- No operation before the last one of a script of the schedule is the terminal. -/
theorem terminal_last (C : T.Closed) {L : Layout} {plan : Array Run} {ops : Array Op}
    (fits : T.Fits L)
    (scripted : script L plan = .ok ops) {j : ℕ} (before : j < ops.size - 1) (level : ℕ) :
    ops[j]? ≠ some (.terminal level) := by
  have erased : ops.toList.map Op.erase = skeleton T.base :=
    (script_erase scripted).trans (C.shape fits)
  obtain ⟨last, size⟩ := C.exists_last
  rw [size_skeleton erased, size, Nat.add_sub_cancel] at before
  exact erased_free erased (C.free size) before level

end Scripts

section Replay

variable {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}

/-- The work of the stage `k`, for a public input with the work bits of the table, a run with no
stop up to and with this work and an ideal sponge: the answer for the events of the stage has the
work bits of the stage. -/
theorem work_answer (C : T.Closed) (bits : T.Bits pub) {k : ℕ} (inside : k < T.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (T.stageIndex pub k + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    worked (answer (T.eventsAt pub proof messages k) 8) (T.bits k) = true := by
  obtain ⟨site, level, at_⟩ := bits k inside
  exact workAt_passed at_ (C.bits_ne_zero inside) ran ideal

/-- With a work bit or more in each stage, the events before the squeeze of a work give the
stage. -/
theorem stage_unique (C : T.Closed) (bits : T.Bits pub) {events : List Duplex.Event} {k k' : ℕ}
    (stage : T.Stage pub events k proof messages)
    (stage' : T.Stage pub events k' proof' messages') : k = k' := by
  have differ : ∀ {k k' : ℕ} {proof proof' : ByteArray} {messages messages' : Array Message},
      k' < k → T.Stage pub events k proof messages → T.Stage pub events k' proof' messages' →
      False := by
    intro k k' proof proof' messages messages' lt stage stage'
    obtain ⟨inside, ⟨rest, decoded⟩, ran, same⟩ := stage
    obtain ⟨inside', ⟨rest', decoded'⟩, ran', same'⟩ := stage'
    obtain ⟨site, level, at_⟩ := bits k inside
    obtain ⟨site', level', at'⟩ := bits k' inside'
    have above : T.stageIndex pub k' + 1 ≤ T.stageIndex pub k := by
      rw [T.stageIndex_lt pub inside, T.stageIndex_lt pub inside']
      exact C.work_lt lt inside
    exact eventsBefore_ne at_ (C.bits_ne_zero inside) at' (C.bits_ne_zero inside') above decoded
      decoded' ran ran' (same.trans same'.symm)
  rcases Nat.lt_trichotomy k k' with lt | eq | gt
  · exact (differ lt stage' stage).elim
  · exact eq
  · exact (differ gt stage stage').elim


/-- On a script of the schedule, a key that no operation of the skeleton from the work of the
stage `j` to the terminal writes has, before the work of each stage `k ≥ j`, the bytes before the
work of the stage `j`. -/
theorem bytes_late (C : T.Closed) (erased : pub.ops.toList.map Op.erase = skeleton T.base)
    {key : Key}
    {j last : ℕ} (size : (skeleton T.base).length = last + 1)
    (held : frees ((T.sk.take last).drop (T.work j)) [key] [] = true) (inside : j < T.n) {k : ℕ}
    (le : j ≤ k) :
    (stateBefore pub proof messages pub.ops (T.stageIndex pub k)).derived.bytes.get? key =
      (stateBefore pub proof messages pub.ops (T.stageIndex pub j)).derived.bytes.get? key := by
  have bounds : T.work j ≤ T.stageIndex pub k ∧ T.stageIndex pub k ≤ last := by
    by_cases inside' : k < T.n
    · rw [T.stageIndex_lt pub inside']
      exact ⟨C.work_mono le inside', Nat.le_of_succ_le (C.work_le_last inside' size)⟩
    · have index : T.stageIndex pub k = last := by
        unfold Stages.stageIndex
        rw [ite_eq_right inside', size_skeleton erased, size, Nat.add_sub_cancel]
      rw [index]
      exact ⟨Nat.le_of_succ_le (C.work_le_last inside size), Nat.le_refl _⟩
  rw [T.stageIndex_lt pub inside]
  refine stateBefore_bytes pub proof messages bounds.1 (K := [key]) (R := [])
    (decide_eq_true fun y member => ?_) key (List.mem_singleton.mpr rfl)
  exact (of_decide_eq_true (joined_frees erased _ _ _ _ held)) y (mem_slice _ bounds.2 member)

/-- On a script of the schedule, the digest of the last block of `t` is the same before the works
of the stages from `tFirst`, and the digest of the last block of `e` is the same before the last
work and before the terminal. -/
theorem digest_late (C : T.Closed) (proof : ByteArray) (messages : Array Message)
    (erased : pub.ops.toList.map Op.erase = skeleton T.base) {j k : ℕ}
    (le : j ≤ k) :
    (T.tFirst ≤ j → T.tDigestAt pub proof messages j = T.tDigestAt pub proof messages k) ∧
      (T.n - 1 ≤ j → T.eDigestAt pub proof messages j = T.eDigestAt pub proof messages k) := by
  obtain ⟨last, size⟩ := C.exists_last
  have outside : ¬j < T.n → T.stageIndex pub j = T.stageIndex pub k := fun out => by
    unfold Stages.stageIndex
    rw [ite_eq_right out, ite_eq_right fun inside => out (Nat.lt_of_le_of_lt le inside)]
  refine ⟨fun late => ?_, fun late => ?_⟩
  · by_cases inside : j < T.n
    · have held : frees ((T.sk.take last).drop (T.work j))
          [⟨T.depth - 1, "terminal_t_last_block_digest", none⟩] [] = true :=
        decide_eq_true fun y member => (of_decide_eq_true (C.tHeld rfl size)) y
          ((List.drop_sublist_drop_left _ (C.work_mono late inside)).subset member)
      have same := C.bytes_late (proof := proof) (messages := messages) erased size held inside le
      show bytesIn (stateBefore pub proof messages pub.ops (T.stageIndex pub j))
          ⟨T.depth - 1, "terminal_t_last_block_digest", none⟩ =
        bytesIn (stateBefore pub proof messages pub.ops (T.stageIndex pub k))
          ⟨T.depth - 1, "terminal_t_last_block_digest", none⟩
      unfold bytesIn
      rw [same]
    · unfold Stages.tDigestAt
      rw [outside inside]
  · by_cases inside : j < T.n
    · have same := C.bytes_late (proof := proof) (messages := messages) erased size
        (C.eHeld (j := j) (by omega) size) inside le
      show bytesIn (stateBefore pub proof messages pub.ops (T.stageIndex pub j))
          ⟨T.depth, "terminal.e_last_block_digest", none⟩ =
        bytesIn (stateBefore pub proof messages pub.ops (T.stageIndex pub k))
          ⟨T.depth, "terminal.e_last_block_digest", none⟩
      unfold bytesIn
      rw [same]
    · unfold Stages.eDigestAt
      rw [outside inside]

end Replay

/-- The script facts of a stage table with the closed facts. -/
def script (C : T.Closed) : Script where
  toStages := T
  positive := C.positive
  late := C.late
  erased := fun fits scripted => (script_erase scripted).trans (C.shape fits)
  work_bits := C.work_bits
  askCount := C.askCount
  digestCount := C.digestCount
  bits_ne_zero := C.bits_ne_zero
  bits_of_scripted := C.bits_of_scripted
  free := fun fits scripted => fun before level => C.terminal_last fits scripted before level
  quiet := C.quiet
  start := C.start
  quietLast := C.quietLast
  work_squeeze := workAt_squeeze
  draw_squeeze := drawAt_squeeze
  work_answer := C.work_answer
  stage_unique := C.stage_unique
  digest_causal := T.digest_causal
  digest_late := fun proof messages erased => fun le => C.digest_late proof messages erased le

end Closed

end Stages

end NightstreamFPrime.Spec.Compression.Akita.Replay
