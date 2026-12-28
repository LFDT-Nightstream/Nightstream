import PglScheduleChecks
import NightstreamFPrime.Spec.Compression.Akita.Replay.Causal
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeRange

set_option autoImplicit false
set_option maxHeartbeats 3000000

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

/-- The operations of the skeleton of `layout20` after the work of the stage `k - 1` up to and
with the work of the stage `k`. -/
def stageOps20 (k : ℕ) : List (Op × ℕ) :=
  (sk20.take (workIndices20.getD k 0 + 1)).drop
    (if k = 0 then 0 else workIndices20.getD (k - 1) 0 + 1)

/-- The stage `k` has at most 5 messages, no payload of `z`, and each message has at most 16384
absorbed bytes. -/
def fits20 (k : ℕ) : Bool :=
  decide (((stageOps20 k).filter fun x => x.1.sends).length ≤ 5) &&
    (stageOps20 k).all fun x => !isBounded x.1 && decide (x.1.cap ≤ 16384)

/-- Each stage of the skeleton of `layout20` has at most 5 messages of at most 16384 absorbed
bytes, and no payload of `z`. -/
theorem skeleton20_fits : (List.range 473).all fits20 = true := by
  unfold fits20 stageOps20
  simp only [List.drop_take]
  checkAkitaStageRanges

/-- The indices of the works of the skeleton of `layout20` grow. -/
theorem workIndices20_step : (List.range 472).all (fun k =>
    decide (workIndices20.getD k 0 < workIndices20.getD (k + 1) 0)) = true := by checkAkitaStageRanges

theorem workIndices20_lt {k : ℕ} (inside : k + 1 < 473) :
    workIndices20.getD k 0 < workIndices20.getD (k + 1) 0 :=
  of_decide_eq_true (List.all_eq_true.mp workIndices20_step k (List.mem_range.mpr (by omega)))

theorem workIndices20_mono {j k : ℕ} (le : j ≤ k) (inside : k < 473) :
    workIndices20.getD j 0 ≤ workIndices20.getD k 0 := by
  induction k with
  | zero =>
      have zero : j = 0 := by omega
      subst zero
      exact Nat.le_refl _
  | succ k ih =>
      rcases Nat.lt_or_ge j (k + 1) with lt | ge
      · exact Nat.le_trans (ih (by omega) (by omega)) (Nat.le_of_lt (workIndices20_lt inside))
      · have last : j = k + 1 := by omega
        subst last
        exact Nat.le_refl _

/-- The count of the draws directly after the work of the stage `k`. -/
def drawCount20 (k : ℕ) : ℕ :=
  ((sk20.drop (workIndices20.getD k 0 + 1)).takeWhile fun x => isDraw x.1).length

/-- The draws of the stage `k`: the operations directly after its work. -/
def stageDraws20 (k : ℕ) : List (Op × ℕ) :=
  (sk20.take (workIndices20.getD k 0 + 1 + drawCount20 k)).drop (workIndices20.getD k 0 + 1)

/-- The draws of the stage `k` are one `.challenge` of at most 22 values, or `.squeeze`
operations and one or more of them, and no operation after them and before the next work is a
draw. -/
def drawsFit20 (k : ℕ) : Bool :=
  (match stageDraws20 k with
    | [(.challenge _ count, _)] => decide (count ≤ 22)
    | draws => !draws.isEmpty && draws.all fun x =>
        match x.1 with
        | .squeeze .. => true
        | _ => false) &&
    (stageDraws20 k).all (fun x => isDraw x.1) &&
    ((sk20.drop (workIndices20.getD k 0 + 1 + drawCount20 k)).takeWhile fun x => !isWork x.1).all
      fun x => !isDraw x.1

/-- The draws of each stage of the skeleton of `layout20` are directly after its work: one
`.challenge` of at most 22 values, or `.squeeze` operations. -/
theorem skeleton20_draws : (List.range 473).all drawsFit20 = true := by
  unfold drawsFit20 stageDraws20
  simp only [List.drop_take]
  checkAkitaStageRanges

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

end NightstreamFPrime.Spec.Compression.Akita.Replay
