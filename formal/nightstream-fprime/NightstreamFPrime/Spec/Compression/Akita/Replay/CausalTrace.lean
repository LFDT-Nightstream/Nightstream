import NightstreamFPrime.Spec.Compression.Akita.Replay.Causal
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeRange

/-! The events of the sponge before the squeeze of the work of a stage are an injective and a
causal image of the byte strings of the stages, for `key20.aks` (Akita revision `d50f700`;
`docs/akita-work/w20/design.md`, decisions D2 and D3; `Replay/StageTrace.lean`,
`Replay/Causal.lean`).

- `inputsFrom_append`, `length_inputsFrom`, `inputsFrom_slice`: the absorbed bytes of a list of
  operations; their count is the count of the reading operations.
- `run_alike_of_inputs`: two runs without a stop of the same operations from alike states, with
  faithful messages and the same absorbed bytes, end in alike states. `run_inputs`: with the same
  events at the end, they have the same absorbed bytes.
- `traceOf_inj`: `traceOf` is injective on lists that fit its caps.
- `SameIdeal`, `step_kept`, `stateBefore_ideal`: the replay keeps the answers of an ideal sponge.
- `eventsBefore … i` are the events before the squeeze of the operation `i`, for each schedule.
  `workAt_squeeze`, `workAt_passed`, `drawAt_squeeze`: the squeeze of a work with bits at `i` and
  of the draws after it are answers for `eventsBefore … i`. `eventsBefore_ne`: a later work of a
  proof and an earlier work of a second proof have different events.

The bits of a work are those of the plan of the public input. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita

section Lists

theorem take_cut {α : Type} (l : List α) {a b : ℕ} (le : a ≤ b) :
    l.take b = l.take a ++ (l.take b).drop a := by
  conv_lhs => rw [← List.take_append_drop a (l.take b)]
  rw [List.take_take, Nat.min_eq_left le]

theorem mem_slice {α : Type} (l : List α) {a c c' : ℕ} (le : c ≤ c') {x : α}
    (member : x ∈ (l.take c).drop a) : x ∈ (l.take c').drop a := by
  have smaller : l.take c = (l.take c').take c := by rw [List.take_take, Nat.min_eq_left le]
  rw [smaller, List.drop_take] at member
  exact List.mem_of_mem_take member

theorem readCount_cons (x : Op × ℕ) (l : List (Op × ℕ)) :
    readCount (x :: l) = (if x.1.reads then 1 else 0) + readCount l := by
  unfold readCount
  rw [List.filter_cons]
  by_cases reads : x.1.reads = true
  · rw [ite_eq_left reads, ite_eq_left reads, List.length_cons, Nat.add_comm]
  · rw [ite_eq_right reads, ite_eq_right reads, Nat.zero_add]

theorem readCount_append (a b : List (Op × ℕ)) :
    readCount (a ++ b) = readCount a + readCount b := by
  unfold readCount
  rw [List.filter_append, List.length_append]

variable (proof proof' : ByteArray) (messages messages' : Array Message)

theorem inputsFrom_append : ∀ (a b : List (Op × ℕ)) (n : ℕ),
    inputsFrom proof messages (a ++ b) n =
      inputsFrom proof messages a n ++ inputsFrom proof messages b (n + readCount a)
  | [], _, _ => rfl
  | x :: a, b, n => by
      rw [List.cons_append, inputsFrom, inputsFrom, inputsFrom_append a b, readCount_cons,
        List.append_assoc, Nat.add_assoc]

/-- The count of the absorbed strings is the count of the reading operations. -/
theorem length_inputsFrom : ∀ (l : List (Op × ℕ)) (n : ℕ),
    (inputsFrom proof messages l n).length = readCount l
  | [], _ => rfl
  | x :: l, n => by
      rw [inputsFrom, List.length_append, length_inputsFrom l, readCount_cons]
      by_cases reads : x.1.reads = true
      · rw [ite_eq_left reads, ite_eq_left reads]
        rfl
      · rw [ite_eq_right reads, ite_eq_right reads]
        rfl

variable {proof proof' messages messages'}

theorem inputsFrom_mid (u v w : List (Op × ℕ))
    (same : inputsFrom proof messages (u ++ v ++ w) 0 =
      inputsFrom proof' messages' (u ++ v ++ w) 0) :
    inputsFrom proof messages v (readCount u) = inputsFrom proof' messages' v (readCount u) := by
  rw [inputsFrom_append, inputsFrom_append, inputsFrom_append, inputsFrom_append] at same
  have front := (List.append_inj same (by
    rw [List.length_append, List.length_append, length_inputsFrom, length_inputsFrom,
      length_inputsFrom, length_inputsFrom])).1
  have mid := (List.append_inj front (by rw [length_inputsFrom, length_inputsFrom])).2
  rw [Nat.zero_add] at mid
  exact mid

/-- Two proofs with the same absorbed bytes of the first `c` operations have the same absorbed
bytes of the operations from `a` to `b ≤ c`. -/
theorem inputsFrom_slice (l : List (Op × ℕ)) {a b c : ℕ} (le : a ≤ b) (le' : b ≤ c)
    (same : inputsFrom proof messages (l.take c) 0 = inputsFrom proof' messages' (l.take c) 0) :
    inputsFrom proof messages ((l.take b).drop a) (readCount (l.take a)) =
      inputsFrom proof' messages' ((l.take b).drop a) (readCount (l.take a)) := by
  have cut : l.take c = l.take a ++ (l.take b).drop a ++ (l.take c).drop b := by
    rw [← take_cut l le]
    exact take_cut l le'
  rw [cut] at same
  exact inputsFrom_mid _ _ _ same

theorem ReadsFrom.take : ∀ (l : List (Op × ℕ)) (n c : ℕ), ReadsFrom proof messages l n →
    ReadsFrom proof messages (l.take c) n
  | [], _, _, _ => by
      rw [List.take_nil]
      trivial
  | _ :: _, _, 0, _ => trivial
  | _ :: l, _, c + 1, reads => ⟨reads.1, ReadsFrom.take l _ c reads.2⟩

theorem ReadsFrom.append : ∀ (a b : List (Op × ℕ)) (n : ℕ),
    ReadsFrom proof messages (a ++ b) n → ReadsFrom proof messages b (n + readCount a)
  | [], _, _, reads => reads
  | x :: a, b, n, reads => by
      rw [readCount_cons, ← Nat.add_assoc]
      exact ReadsFrom.append a b _ reads.2

end Lists

namespace Replayer

section Runs

variable (pub : Public) (proof proof' : ByteArray) (messages messages' : Array Message)

/-- Two steps without a stop of one reading operation from alike states, with faithful messages
and the same absorbed bytes, end in alike states. -/
theorem read_alike_of_input (i : ℕ) (op : Op) (reads : op.reads = true) {s s' : Replayer}
    (alike : Alike s s') (next : s.next = s'.next)
    (ran : (((step pub proof messages i op).run).run s).1 = .ok ())
    (ran' : (((step pub proof' messages' i op).run).run s').1 = .ok ())
    (faithful : op.stores = true → ∀ m m', messages[s.next]? = some m →
      messages'[s.next]? = some m' → op.input proof m = op.input proof' m' → m.data = m'.data)
    (input : inputAt proof messages op s.next = inputAt proof' messages' op s.next) :
    Alike (((step pub proof messages i op).run).run s).2
      (((step pub proof' messages' i op).run).run s').2 := by
  obtain ⟨m, found, sponge, cored⟩ := step_read pub proof messages i op s reads ran
  obtain ⟨m', found', sponge', cored'⟩ := step_read pub proof' messages' i op s' reads ran'
  rw [← next] at found'
  simp only [inputAt, found, found'] at input
  refine ⟨by rw [sponge, sponge', alike.1, input], ?_⟩
  rw [cored, cored', alike.2]
  by_cases stores : op.stores = true
  · rw [faithful stores m m' found found' input]
  · rw [store_quiet (Bool.eq_false_iff.mpr stores), store_quiet (Bool.eq_false_iff.mpr stores)]

/-- Two runs without a stop of the same operations from alike states, with faithful messages and
the same absorbed bytes, end in alike states. -/
theorem run_alike_of_inputs : ∀ (l : List (Op × ℕ)) (s s' : Replayer), Alike s s' →
    s.next = s'.next →
    (runFrom pub proof messages l s).1 = .ok () → (runFrom pub proof' messages' l s').1 = .ok () →
    Faithful proof proof' messages messages' l s.next →
    inputsFrom proof messages l s.next = inputsFrom proof' messages' l s.next →
    Alike (runFrom pub proof messages l s).2 (runFrom pub proof' messages' l s').2
  | [], _, _, alike, _, _, _, _, _ => alike
  | x :: l, s, s', alike, next, ran, ran', faithful, inputs => by
      obtain ⟨stepped, tail⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ran
      obtain ⟨stepped', tail'⟩ := (runFrom_cons_fst pub proof' messages' _ _ _).mp ran'
      rw [runFrom_cons_snd pub proof messages _ _ _ stepped,
        runFrom_cons_snd pub proof' messages' _ _ _ stepped']
      rw [inputsFrom, inputsFrom] at inputs
      obtain ⟨head, rest⟩ := List.append_inj inputs (by split <;> rfl)
      have after : Alike (((step pub proof messages x.2 x.1).run).run s).2
          (((step pub proof' messages' x.2 x.1).run).run s').2 := by
        by_cases reads : x.1.reads = true
        · refine read_alike_of_input pub proof proof' messages messages' x.2 x.1 reads alike next
            stepped stepped' faithful.1 ?_
          simp only [ite_eq_left reads] at head
          exact List.head_eq_of_cons_eq head
        · by_cases still : (∃ key check, x.1 = .check key check) ∨ ∃ level, x.1 = .terminal level
          · exact (step_inert pub proof messages x.2 x.1 s still).symm.trans
              (alike.trans (step_inert pub proof' messages' x.2 x.1 s' still))
          · exact (step_sim pub proof proof' messages messages' x.2 x.1
              (Bool.eq_false_iff.mpr reads) (fun key check same => still (Or.inl ⟨key, check, same⟩))
              (fun level same => still (Or.inr ⟨level, same⟩)) s s' alike).2
      have moved := step_next pub proof messages x.2 x.1 s stepped
      have moved' := step_next pub proof' messages' x.2 x.1 s' stepped'
      refine run_alike_of_inputs l _ _ after (by rw [moved, moved', next]) tail tail' ?_ ?_
      · rw [moved]
        exact faithful.2
      · rw [moved]
        exact rest

/-- Two steps without a stop of one reading operation from alike states, with events after them
that agree up to the events of the later operations, absorb the same bytes. -/
theorem read_input (i : ℕ) (op : Op) (reads : op.reads = true) {s s' : Replayer}
    (alike : Alike s s') (next : s.next = s'.next)
    (ran : (((step pub proof messages i op).run).run s).1 = .ok ())
    (ran' : (((step pub proof' messages' i op).run).run s').1 = .ok ())
    (later : ∃ T T', T ++ (((step pub proof messages i op).run).run s).2.sponge.events =
      T' ++ (((step pub proof' messages' i op).run).run s').2.sponge.events) :
    inputAt proof messages op s.next = inputAt proof' messages' op s.next := by
  obtain ⟨m, found, sponge, -⟩ := step_read pub proof messages i op s reads ran
  obtain ⟨m', found', sponge', -⟩ := step_read pub proof' messages' i op s' reads ran'
  rw [← next] at found'
  obtain ⟨pre, tail⟩ := op.tail_events
  obtain ⟨T, T', agree⟩ := later
  rw [sponge, sponge', tail, tail, Duplex.absorb_events, Duplex.absorb_events, ← alike.1,
    ← List.append_assoc, ← List.append_assoc] at agree
  have cut := (List.append_inj' agree rfl).2
  simp only [inputAt, found, found']
  injection cut with head
  injection head

/-- Two runs without a stop of the same operations from alike states, with faithful messages and
events at the end that agree up to a prefix, absorb the same bytes. -/
theorem run_inputs : ∀ (l : List (Op × ℕ)) (s s' : Replayer), Alike s s' → s.next = s'.next →
    (runFrom pub proof messages l s).1 = .ok () → (runFrom pub proof' messages' l s').1 = .ok () →
    Faithful proof proof' messages messages' l s.next →
    (∃ T T', T ++ (runFrom pub proof messages l s).2.sponge.events =
      T' ++ (runFrom pub proof' messages' l s').2.sponge.events) →
    inputsFrom proof messages l s.next = inputsFrom proof' messages' l s.next
  | [], _, _, _, _, _, _, _, _ => rfl
  | x :: l, s, s', alike, next, ran, ran', faithful, later => by
      obtain ⟨stepped, tail⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ran
      obtain ⟨stepped', tail'⟩ := (runFrom_cons_fst pub proof' messages' _ _ _).mp ran'
      rw [runFrom_cons_snd pub proof messages _ _ _ stepped,
        runFrom_cons_snd pub proof' messages' _ _ _ stepped'] at later
      obtain ⟨T, T', agree⟩ := later
      obtain ⟨U, grown⟩ := runFrom_suffix pub proof messages l
        (((step pub proof messages x.2 x.1).run).run s).2
      obtain ⟨U', grown'⟩ := runFrom_suffix pub proof' messages' l
        (((step pub proof' messages' x.2 x.1).run).run s').2
      have here : ∃ T T', T ++ (((step pub proof messages x.2 x.1).run).run s).2.sponge.events =
          T' ++ (((step pub proof' messages' x.2 x.1).run).run s').2.sponge.events := by
        refine ⟨T ++ U, T' ++ U', ?_⟩
        rw [List.append_assoc, List.append_assoc, ← grown, ← grown']
        exact agree
      have after : Alike (((step pub proof messages x.2 x.1).run).run s).2
          (((step pub proof' messages' x.2 x.1).run).run s').2 := by
        by_cases reads : x.1.reads = true
        · exact read_alike pub proof proof' messages messages' x.2 x.1 reads alike next stepped
            stepped' faithful.1 here
        · by_cases still : (∃ key check, x.1 = .check key check) ∨ ∃ level, x.1 = .terminal level
          · exact (step_inert pub proof messages x.2 x.1 s still).symm.trans
              (alike.trans (step_inert pub proof' messages' x.2 x.1 s' still))
          · exact (step_sim pub proof proof' messages messages' x.2 x.1
              (Bool.eq_false_iff.mpr reads) (fun key check same => still (Or.inl ⟨key, check, same⟩))
              (fun level same => still (Or.inr ⟨level, same⟩)) s s' alike).2
      have moved := step_next pub proof messages x.2 x.1 s stepped
      have moved' := step_next pub proof' messages' x.2 x.1 s' stepped'
      have rest := run_inputs l _ _ after (by rw [moved, moved', next]) tail tail'
        (by rw [moved]; exact faithful.2) ⟨T, T', agree⟩
      rw [moved] at rest
      rw [inputsFrom, inputsFrom, rest]
      by_cases reads : x.1.reads = true
      · simp only [ite_eq_left reads]
        rw [read_input pub proof proof' messages messages' x.2 x.1 reads alike next stepped stepped'
          here]
      · simp only [ite_eq_right reads]

end Runs

end Replayer

open Replayer

section Trace

theorem length_bytesOf (bytes : ByteArray) : (bytesOf bytes).length = bytes.size := by
  unfold bytesOf
  rw [List.length_map, Array.length_toList, ByteArray.size_data]

theorem bytesOf_injective : Function.Injective bytesOf := by
  intro a b same
  have lists : a.data.toList = b.data.toList :=
    (List.map_injective_iff (f := fun byte : UInt8 => (⟨byte.toNat, byte.toNat_lt⟩ : Fin 256))).mpr
      (fun (x y : UInt8) (h : (⟨x.toNat, x.toNat_lt⟩ : Fin 256) = ⟨y.toNat, y.toNat_lt⟩) =>
        UInt8.toNat_inj.mp (congrArg Fin.val h)) same
  exact ByteArray.ext (Array.toList_inj.mp lists)

/-- The strings of the trace of a list that fits the caps are the strings of the list. -/
theorem traceOf_strings {count bytes : ℕ} {strings : List ByteArray}
    (short : strings.length ≤ count) (fits : ∀ string ∈ strings, string.size ≤ bytes) :
    (traceOf count bytes strings).1.map Subtype.val = strings.map bytesOf := by
  show List.map Subtype.val ((strings.take count).map _) = strings.map bytesOf
  rw [List.take_of_length_le short, List.map_map]
  refine List.map_congr_left fun string member => ?_
  exact List.take_of_length_le (by rw [length_bytesOf]; exact fits string member)

/-- `traceOf` is injective on the lists of at most `count` strings of at most `bytes` bytes. -/
theorem traceOf_inj {count bytes : ℕ} {a b : List ByteArray} (short : a.length ≤ count)
    (short' : b.length ≤ count) (fits : ∀ string ∈ a, string.size ≤ bytes)
    (fits' : ∀ string ∈ b, string.size ≤ bytes)
    (same : traceOf count bytes a = traceOf count bytes b) : a = b := by
  have lists : a.map bytesOf = b.map bytesOf := by
    rw [← traceOf_strings short fits, ← traceOf_strings short' fits', same]
  exact List.map_injective_iff.mpr bytesOf_injective lists

end Trace

section Skeleton

/-- The operation has a message in a script with its work bits: it reads a message, or it is a
work. -/
def Op.sends : Op → Bool
  | .fields .. | .exts .. | .integer .. | .digest .. | .bounded .. | .foldNonce .. | .work .. => true
  | _ => false

/-- The most bytes that the step of the operation absorbs for its message; 0 for the payload of
`z`, which has no cap in the skeleton. -/
def Op.cap : Op → ℕ
  | .fields _ count => 8 * count
  | .exts _ count => 16 * count
  | .integer _ => 16
  | .digest _ => 32
  | .work .. | .foldNonce .. => 8
  | _ => 0

/-- The operation reads the payload of `z`. -/
def isBounded : Op → Bool
  | .bounded .. => true
  | _ => false

theorem Op.sends_erase {op : Op} (reads : op.reads = true) : op.erase.sends = true := by
  cases op <;> first | rfl | simp [Op.reads] at reads

theorem Op.cap_erase (op : Op) : op.erase.cap = op.cap := by cases op <;> rfl

theorem isBounded_erase (op : Op) : isBounded op.erase = isBounded op := by cases op <;> rfl

theorem isDraw_erase (op : Op) : isDraw op.erase = isDraw op := by cases op <;> rfl

end Skeleton

section Fit

/-- The absorbed bytes of a message that `Wire.read` gives, other than the payload of `z`, are at
most `Op.cap` bytes. -/
theorem input_size {proof : ByteArray} {at_ : ℕ} {op : Op} {m : Message}
    (read : Wire.read proof at_ op = some (some m)) (open_ : isBounded op = false) :
    (op.input proof m).size ≤ op.cap := by
  cases op with
  | fields key count =>
      simp only [Wire.read, Option.map_eq_some_iff] at read
      obtain ⟨v, -, made⟩ := read
      cases made
      show (proof.extract at_ (at_ + 8 * count)).size ≤ 8 * count
      rw [ByteArray.size_extract]
      omega
  | exts key count =>
      simp only [Wire.read, Option.map_eq_some_iff] at read
      obtain ⟨v, -, made⟩ := read
      cases made
      show (proof.extract at_ (at_ + 16 * count)).size ≤ 16 * count
      rw [ByteArray.size_extract]
      omega
  | integer key =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · cases read
        show (proof.extract at_ (at_ + 16)).size ≤ 16
        rw [ByteArray.size_extract]
        omega
  | digest key =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · cases read
        show (proof.extract at_ (at_ + 32)).size ≤ 32
        rw [ByteArray.size_extract]
        omega
  | bounded key most => cases open_
  | work site level bits =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · simp only [Option.map_eq_some_iff] at read
        obtain ⟨⟨value, size, canonical⟩, -, made⟩ := read
        cases made
        exact Nat.le_of_eq (le64_size value)
  | foldNonce level width =>
      simp only [Wire.read, Option.bind_eq_some_iff] at read
      obtain ⟨⟨value, size, canonical⟩, -, made⟩ := read
      dsimp only at made
      split at made
      · cases made
        exact Nat.le_of_eq (le64_size value)
      · cases made
  | _ => simp [Wire.read] at read

theorem inputsFrom_fit {proof : ByteArray} {messages : Array Message} (most : ℕ) :
    ∀ (l : List (Op × ℕ)) (n : ℕ), ReadsFrom proof messages l n →
      (∀ x ∈ l, isBounded x.1 = false ∧ x.1.cap ≤ most) →
      ∀ string ∈ inputsFrom proof messages l n, string.size ≤ most
  | [], _, _, _, _, member => by cases member
  | x :: l, n, reads, caps, string, member => by
      rw [inputsFrom, List.mem_append] at member
      rcases member with head | tail
      · by_cases reading : x.1.reads = true
        · rw [ite_eq_left reading, List.mem_singleton] at head
          obtain ⟨m, at_, found, read⟩ := reads.1 reading
          have cap := caps x List.mem_cons_self
          rw [head]
          simp only [inputAt, found]
          exact Nat.le_trans (input_size read cap.1) cap.2
        · rw [ite_eq_right reading] at head
          cases head
      · exact inputsFrom_fit most l _ reads.2
          (fun y inside => caps y (List.mem_cons_of_mem _ inside)) string tail

theorem readCount_le : ∀ l : List (Op × ℕ),
    readCount l ≤ ((l.map eraseAt).filter fun x => x.1.sends).length
  | [] => Nat.le_refl _
  | x :: l => by
      have ih := readCount_le l
      rw [readCount_cons, List.map_cons, List.filter_cons]
      by_cases reads : x.1.reads = true
      · have sends : (eraseAt x).1.sends = true := Op.sends_erase reads
        rw [ite_eq_left reads, ite_eq_left sends, List.length_cons]
        omega
      · rw [ite_eq_right reads]
        split
        · rw [List.length_cons]
          omega
        · omega

end Fit

section Stages

variable (pub : Public) (proof proof' : ByteArray) (messages messages' : Array Message)

/-- The events of the sponge directly before the squeeze of the operation `i`: the absorb of the
message of the operation, then the events of the state before the operation. -/
def eventsBefore (i : ℕ) : List Duplex.Event :=
  (inputsFrom proof messages ((pub.ops.zipIdx.toList.take (i + 1)).drop i)
      (readCount (pub.ops.zipIdx.toList.take i))).map Duplex.Event.absorb ++
    (stateBefore pub proof messages pub.ops i).sponge.events

variable {pub proof proof' messages messages'}

/-- The events before the squeeze of an operation give the events before the operation and the
absorbed bytes of the operation. -/
theorem eventsBefore_parts {i : ℕ}
    (events : eventsBefore pub proof messages i = eventsBefore pub proof' messages' i) :
    inputsFrom proof messages ((pub.ops.zipIdx.toList.take (i + 1)).drop i)
        (readCount (pub.ops.zipIdx.toList.take i)) =
      inputsFrom proof' messages' ((pub.ops.zipIdx.toList.take (i + 1)).drop i)
        (readCount (pub.ops.zipIdx.toList.take i)) ∧
      (stateBefore pub proof messages pub.ops i).sponge.events =
        (stateBefore pub proof' messages' pub.ops i).sponge.events := by
  unfold eventsBefore at events
  obtain ⟨nonce, before⟩ := List.append_inj events (by
    rw [List.length_map, List.length_map, length_inputsFrom, length_inputsFrom])
  exact ⟨(List.map_injective_iff (f := Duplex.Event.absorb)).mpr
    (fun _ _ h => Duplex.Event.absorb.inj h) nonce, before⟩

end Stages

namespace Replayer

section Ideal

/-- The two sponges have the same answers. -/
def SameIdeal (a b : Duplex) : Prop := a.ideal = b.ideal

theorem kept_path : Path SameIdeal := ⟨fun _ => rfl, fun first second => first.trans second⟩

theorem kept_absorb (bytes : ByteArray) : Moves SameIdeal (absorb bytes) := fun s =>
  (Duplex.absorb_ideal s.sponge bytes).symm

theorem kept_squeeze (count : ℕ) : Moves SameIdeal (squeeze count) := fun s =>
  (Duplex.squeeze_ideal s.sponge count).symm

macro "replay_kept_step" : tactic => `(tactic| repeat' (first
  | with_reducible exact moves_pure kept_path _ | with_reducible exact moves_throw kept_path _
  | with_reducible exact moves_get kept_path
  | with_reducible exact kept_squeeze _ | with_reducible exact kept_absorb _
  | with_reducible exact moves_message kept_path _ _
  | with_reducible exact moves_recorded kept_path _ | with_reducible exact moves_first kept_path _
  | with_reducible exact moves_pointBefore kept_path _
  | with_reducible exact moves_record kept_path _ _
  | with_reducible exact moves_value kept_path _ _ _
  | with_reducible exact moves_draw kept_path _ _ _ _ _
  | with_reducible exact moves_terminalWith kept_path _ _ _
  | with_reducible exact moves_checkWith kept_path _ _ _ _ _
  | with_reducible exact moves_mapM kept_path (fun _ => moves_recorded kept_path _) _
  | with_reducible exact moves_decodeExts kept_path _
  | (with_reducible refine moves_modify kept_path fun _ => ?_; rfl)
  | refine moves_bind kept_path ?_ fun _ => ?_
  | split))

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- Each step of the replay keeps the answers of the sponge. -/
theorem step_kept (i : ℕ) (op : Op) : Moves SameIdeal (step pub proof messages i op) := by
  cases op <;> simp only [step] <;> replay_kept_step

/-- A run of the replay keeps the answers of the sponge. -/
theorem runFrom_kept : ∀ (l : List (Op × ℕ)) (s : Replayer),
    (runFrom pub proof messages l s).2.sponge.ideal = s.sponge.ideal
  | [], _ => rfl
  | x :: l, s => by
      have stepped := step_kept pub proof messages x.2 x.1 s
      rw [runFrom_cons]
      rcases found : ((step pub proof messages x.2 x.1).run).run s with ⟨_ | _, s₁⟩
      · rw [found] at stepped
        exact stepped.symm
      · rw [found] at stepped
        exact (runFrom_kept l s₁).trans stepped.symm

/-- The sponge of each state of the replay has the answers of the sponge of the public input. -/
theorem stateBefore_ideal (ops : Array Op) (c : ℕ) :
    (stateBefore pub proof messages ops c).sponge.ideal = pub.sponge.ideal := by
  unfold stateBefore
  rw [runFrom_kept]
  simp only [channelStart, channel, Duplex.absorb_ideal]

/-- The count of the bytes that a draw squeezes. -/
def _root_.NightstreamFPrime.Spec.Compression.Akita.Replay.Op.drawBytes : Op → ℕ
  | .challenge _ count => poolBytes (2 * count)
  | .squeeze _ _ G => G.messageBytes
  | _ => 0

theorem sponge_bind_squeeze {β : Type} (count : ℕ) (f : ByteArray → ReplayM β)
    (still : ∀ bytes, Moves (fun a b : Duplex => a = b) (f bytes)) (s : Replayer) :
    (((squeeze count >>= f).run).run s).2.sponge = (s.sponge.squeeze count).2 := by
  rw [run_bind, run_squeeze]
  exact (still _ _).symm

/-- The step of a draw squeezes `Op.drawBytes` bytes and does not change the sponge after
that. -/
theorem step_draw (i : ℕ) (op : Op) (draws : isDraw op = true) (s : Replayer) :
    (((step pub proof messages i op).run).run s).2.sponge = (s.sponge.squeeze op.drawBytes).2 := by
  cases op with
  | challenge key count =>
      simp only [step]
      exact sponge_bind_squeeze _ _ (fun _ => by replay_moves eq_path) s
  | squeeze level group G =>
      simp only [step]
      exact sponge_bind_squeeze _ _ (fun bytes => moves_draw eq_path i level group G bytes) s
  | _ => cases draws

/-- A run without a stop of draws adds one squeeze for each draw to the events of the sponge. -/
theorem runFrom_draws : ∀ (l : List (Op × ℕ)) (s : Replayer), (∀ x ∈ l, isDraw x.1 = true) →
    (runFrom pub proof messages l s).1 = .ok () →
    (runFrom pub proof messages l s).2.sponge.events =
      (l.reverse.map fun x => Duplex.Event.squeeze x.1.drawBytes) ++ s.sponge.events
  | [], _, _, _ => rfl
  | x :: l, s, draws, ran => by
      obtain ⟨stepped, tail⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ran
      rw [runFrom_cons_snd pub proof messages _ _ _ stepped,
        runFrom_draws l _ (fun y inside => draws y (List.mem_cons_of_mem _ inside)) tail,
        step_draw pub proof messages x.2 x.1 (draws x List.mem_cons_self), Duplex.squeeze_events,
        List.reverse_cons, List.map_append, List.append_assoc]
      rfl

/-- A step without a stop of a work with `bits > 0`: the 8 bytes that it squeezes after the
absorb of its nonce have the work. -/
theorem step_work_passed (i : ℕ) (site : Site) (level bits : ℕ) (s : Replayer)
    (positive : bits ≠ 0)
    (ran : (((step pub proof messages i (.work site level bits)).run).run s).1 = .ok ()) :
    ∃ m, messages[s.next]? = some m ∧
      worked ((s.sponge.absorb ((Op.work site level bits).input proof m)).squeeze 8).1 bits =
        true := by
  cases found : messages[s.next]? with
  | none =>
      simp only [step, positive, ↓reduceIte, run_bind, run_message, found] at ran
      cases ran
  | some m =>
      refine ⟨m, rfl, ?_⟩
      cases data : m.data with
      | nonce nonce canonical =>
          have input : (Op.work site level bits).input proof m = le64 nonce := by
            simp only [Op.input, data]
          rw [input]
          simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
          split at ran
          · simp only [run_bind, run_absorb, run_squeeze, run_modify] at ran
            split at ran
            · rename_i passed
              exact passed
            · cases ran
          · cases ran
      | _ =>
          simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
          cases ran

end Ideal

end Replayer

section Squeezes

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The events before the squeeze of an operation that reads the message `m`: the absorb of the
bytes of `m`, then the events before the operation. -/
theorem eventsBefore_read {i : ℕ} {op : Op} (at_ : pub.ops[i]? = some op)
    (reads : op.reads = true)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take i) (channelStart pub)).1 =
      .ok ())
    {m : Message} (found : messages[(stateBefore pub proof messages pub.ops i).next]? = some m) :
    eventsBefore pub proof messages i = .absorb (op.input proof m) ::
      (stateBefore pub proof messages pub.ops i).sponge.events := by
  have next : (stateBefore pub proof messages pub.ops i).next =
      readCount (pub.ops.zipIdx.toList.take i) :=
    (runFrom_next pub proof messages _ _ ran).trans (Nat.zero_add _)
  rw [next] at found
  have short : (pub.ops.zipIdx.toList.take i).length = i := by
    rw [List.length_take, Array.length_toList, Array.size_zipIdx]
    exact Nat.min_eq_left (Nat.le_of_lt (Array.getElem?_eq_some_iff.mp at_).1)
  unfold eventsBefore
  rw [take_succ_zipIdx pub.ops at_, List.drop_left' short, inputsFrom, ite_eq_left reads]
  simp only [inputAt, found]
  rfl

/-- The squeeze of a work at the index `i`, for a work with bits, a run with no stop up to and
with this work and an ideal sponge: the work reads a message `m`, the events before its squeeze
are `eventsBefore … i`, its 8 bytes are the answer for these events, and the events after the work
are this squeeze and `eventsBefore … i`. -/
theorem workAt_squeeze {i : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[i]? = some (.work site level bits)) (positive : bits ≠ 0)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (i + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ m, messages[(stateBefore pub proof messages pub.ops i).next]? = some m ∧
      eventsBefore pub proof messages i = .absorb ((Op.work site level bits).input proof m) ::
        (stateBefore pub proof messages pub.ops i).sponge.events ∧
      (((stateBefore pub proof messages pub.ops i).sponge.absorb
        ((Op.work site level bits).input proof m)).squeeze 8).1 =
          answer (eventsBefore pub proof messages i) 8 ∧
      (stateBefore pub proof messages pub.ops (i + 1)).sponge.events =
        .squeeze 8 :: eventsBefore pub proof messages i := by
  obtain ⟨stepped, after⟩ := stateBefore_succ pub proof messages pub.ops at_ ran
  obtain ⟨m, found, sponge⟩ := step_work pub proof messages _ site level bits _ positive stepped
  have before := runFrom_take_ok pub proof messages _ i _ ran
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  have reads : (Op.work site level bits).reads = true := by simpa [Op.reads] using positive
  have events := eventsBefore_read at_ reads before found
  have live : ((stateBefore pub proof messages pub.ops i).sponge.absorb
      ((Op.work site level bits).input proof m)).ideal = some answer := by
    rw [Duplex.absorb_ideal, stateBefore_ideal]
    exact ideal
  refine ⟨m, found, events, ?_, ?_⟩
  · rw [Duplex.squeeze_of_ideal _ (by decide) live, Duplex.absorb_events, events]
  · rw [after, sponge, Duplex.squeeze_events, Duplex.absorb_events, events]

/-- A work at the index `i`, for a work with bits, a run with no stop up to and with this work and
an ideal sponge: the answer for `eventsBefore … i` has the work. -/
theorem workAt_passed {i : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[i]? = some (.work site level bits)) (positive : bits ≠ 0)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (i + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    worked (answer (eventsBefore pub proof messages i) 8) bits = true := by
  obtain ⟨stepped, -⟩ := stateBefore_succ pub proof messages pub.ops at_ ran
  obtain ⟨m, found, passed⟩ :=
    step_work_passed pub proof messages _ site level bits _ positive stepped
  obtain ⟨m', found', -, squeezed, -⟩ := workAt_squeeze at_ positive ran ideal
  rw [found] at found'
  cases found'
  rw [← squeezed]
  exact passed

/-- The squeeze of an operation after draws that follow a work at the index `i`, for a work with
bits, a run with no stop before the operation `c` and an ideal sponge: the events before `c` are
one squeeze for each draw, the squeeze of the work and `eventsBefore … i`, and a squeeze at `c` is
the answer for these events. -/
theorem drawAt_squeeze {i c : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[i]? = some (.work site level bits)) (positive : bits ≠ 0) (after : i + 1 ≤ c)
    (draws : ∀ x ∈ (pub.ops.zipIdx.toList.take c).drop (i + 1), isDraw x.1 = true)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    (stateBefore pub proof messages pub.ops c).sponge.events =
        (((pub.ops.zipIdx.toList.take c).drop (i + 1)).reverse.map fun x =>
          Duplex.Event.squeeze x.1.drawBytes) ++ .squeeze 8 :: eventsBefore pub proof messages i ∧
      ∀ count, count ≠ 0 →
        ((stateBefore pub proof messages pub.ops c).sponge.squeeze count).1 =
          answer ((((pub.ops.zipIdx.toList.take c).drop (i + 1)).reverse.map
            fun x => Duplex.Event.squeeze x.1.drawBytes) ++
              .squeeze 8 :: eventsBefore pub proof messages i) count := by
  obtain ⟨first, rest, cut⟩ := stateBefore_le pub proof messages pub.ops after ran
  obtain ⟨-, -, -, -, base⟩ := workAt_squeeze at_ positive first ideal
  have events : (stateBefore pub proof messages pub.ops c).sponge.events =
      (((pub.ops.zipIdx.toList.take c).drop (i + 1)).reverse.map fun x =>
        Duplex.Event.squeeze x.1.drawBytes) ++ .squeeze 8 :: eventsBefore pub proof messages i := by
    rw [cut, runFrom_draws pub proof messages _ _ draws rest, base]
  refine ⟨events, fun count positive' => ?_⟩
  rw [Duplex.squeeze_of_ideal _ positive'
    ((stateBefore_ideal pub proof messages pub.ops c).trans ideal), events]

variable (proof messages) in
/-- For a work with bits, the events before the squeeze of the work are one absorb and the events
before the work. -/
theorem eventsBefore_split {i : ℕ} {site : Site} {level bits : ℕ}
    (at_ : pub.ops[i]? = some (.work site level bits)) (positive : bits ≠ 0) :
    ∃ nonce : List Duplex.Event, nonce.length = 1 ∧
      eventsBefore pub proof messages i =
        nonce ++ (stateBefore pub proof messages pub.ops i).sponge.events := by
  refine ⟨(inputsFrom proof messages ((pub.ops.zipIdx.toList.take (i + 1)).drop i)
    (readCount (pub.ops.zipIdx.toList.take i))).map Duplex.Event.absorb, ?_, rfl⟩
  have short : (pub.ops.zipIdx.toList.take i).length = i := by
    rw [List.length_take, Array.length_toList, Array.size_zipIdx]
    exact Nat.min_eq_left (Nat.le_of_lt (Array.getElem?_eq_some_iff.mp at_).1)
  rw [List.length_map, length_inputsFrom, take_succ_zipIdx pub.ops at_, List.drop_left' short]
  simp [readCount, Op.reads, positive]

/-- A work with bits at the index `i` of a proof has more events before its squeeze than a work
with bits at an index `i' < i` of a second proof. -/
theorem eventsBefore_ne {proof' : ByteArray} {messages' : Array Message} {i i' : ℕ}
    {site site' : Site} {level level' bits bits' : ℕ}
    (at_ : pub.ops[i]? = some (.work site level bits)) (positive : bits ≠ 0)
    (at' : pub.ops[i']? = some (.work site' level' bits')) (positive' : bits' ≠ 0)
    (above : i' + 1 ≤ i) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take i) (channelStart pub)).1 =
      .ok ())
    (ran' : (runFrom pub proof' messages' (pub.ops.zipIdx.toList.take i') (channelStart pub)).1 =
      .ok ()) :
    eventsBefore pub proof messages i ≠ eventsBefore pub proof' messages' i' := by
  intro events
  obtain ⟨N, one, split⟩ := eventsBefore_split proof messages at_ positive
  obtain ⟨N', one', split'⟩ := eventsBefore_split proof' messages' at' positive'
  obtain ⟨okNext, -, cutNext⟩ := stateBefore_le pub proof messages pub.ops above ran
  obtain ⟨V, grown⟩ := runFrom_suffix pub proof messages
    ((pub.ops.zipIdx.toList.take i).drop (i' + 1))
    (stateBefore pub proof messages pub.ops (i' + 1))
  rw [← cutNext] at grown
  obtain ⟨stepped, after⟩ := stateBefore_succ pub proof messages pub.ops at' okNext
  obtain ⟨m, -, sponge⟩ := step_work pub proof messages _ site' level' _ _ positive' stepped
  have worked : (stateBefore pub proof messages pub.ops (i' + 1)).sponge.events =
      .squeeze 8 :: .absorb ((Op.work site' level' bits').input proof m) ::
        (stateBefore pub proof messages pub.ops i').sponge.events := by
    rw [after, sponge, Duplex.squeeze_events, Duplex.absorb_events]
  have okHere := runFrom_take_ok pub proof messages _ i' _ okNext
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at okHere
  have chain : (N ++ (V ++ [Duplex.Event.squeeze 8,
        .absorb ((Op.work site' level' bits').input proof m)])) ++
        (stateBefore pub proof messages pub.ops i').sponge.events =
      N' ++ (stateBefore pub proof' messages' pub.ops i').sponge.events := by
    rw [← split', ← events, split, grown, worked]
    simp
  have alike : Alike (stateBefore pub proof messages pub.ops i')
      (stateBefore pub proof' messages' pub.ops i') :=
    run_alike pub proof proof' messages messages' _ _ _ (Alike.refl _) rfl okHere ran'
      (Faithful.take _ 0 _ (decode_faithful decoded decoded')) ⟨_, _, chain⟩
  have lengths := congrArg List.length chain
  rw [congrArg Duplex.events alike.1] at lengths
  simp only [List.length_append, List.length_cons, List.length_nil] at lengths
  omega

end Squeezes

end NightstreamFPrime.Spec.Compression.Akita.Replay
