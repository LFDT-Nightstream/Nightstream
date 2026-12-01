import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestBytes

/-! The run of the replay of the bytes of placed data before an operation is a function of the
data of the reading operations before it (Akita revision `d50f700`; `Replayer.step` of
`Replay/Transcript.lean`, `encodeProof` of `Replay/EncodeProof.lean`, `Encode.place` of
`Replay/EncodePlace.lean`).

- `SameMessage … j`: two proofs have the same message at the index `j`, with the same absorbed
  bytes `Op.input` for each operation. `step_same`: the step of an operation reads the proof only
  there, so it gives the same result and the same state. `runFrom_same`: the same for a run.
- `Encode.place_getElem?`: data that agree on the first `n` entries give the same first `n`
  messages. `Encode.encodeFrom_take`: the bytes of the first `n` messages are a prefix of the bytes
  of all messages. `Encode.end_le`: each of the first `n` messages of a script ends in this prefix.
- `runFrom_placed`: data with `Encode.DataFit` and other data that agree at each reading operation
  before `c` give the same run of the operations before `c`: the same result and the same state.
  So the state has the same drawn fold challenges (`Derived.drawn`) and the same sum-check rounds,
  and the absence of a stop moves from the first data to the second. The second data need no
  `Encode.DataFit`. `stateBefore_placed`: the state of this run. `honestData_agree`: two datum
  functions that agree at each reading operation before `c` give such data. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open Replayer

section Same

variable {proof proof' : ByteArray} {messages messages' : Array Message}

/-- Two proofs have the same message at the index `j`, and the same absorbed bytes of this message
for each operation. -/
def SameMessage (proof proof' : ByteArray) (messages messages' : Array Message) (j : ℕ) : Prop :=
  messages[j]? = messages'[j]? ∧ ∀ m, messages[j]? = some m → ∀ op : Op,
    op.input proof m = op.input proof' m

/-- Each proof has the same message as itself at each index. -/
theorem SameMessage.refl (proof : ByteArray) (messages : Array Message) (j : ℕ) :
    SameMessage proof proof messages messages j :=
  ⟨rfl, fun _ _ _ => rfl⟩

namespace Replayer

variable (pub : Public)

/-- The step of an operation gives the same result and the same state on two proofs with the same
message at the counter, when the operation reads. -/
theorem step_same (i : ℕ) (op : Op) (s : Replayer)
    (same : op.reads = true → SameMessage proof proof' messages messages' s.next) :
    ((step pub proof messages i op).run).run s = ((step pub proof' messages' i op).run).run s := by
  by_cases reading : op.reads = true
  · obtain ⟨found, input⟩ := same reading
    rcases at_ : messages[s.next]? with _ | m
    · have at' : messages'[s.next]? = none := found.symm.trans at_
      cases op <;> simp [Op.reads] at reading
      case work site level bits =>
        simp only [step, reading, ↓reduceIte, run_bind, run_message, at_, at']
      all_goals simp only [step, run_bind, run_message, at_, at']
    · have at' : messages'[s.next]? = some m := found.symm.trans at_
      have equal := input m at_ op
      cases op <;> simp [Op.reads] at reading
      case work site level bits =>
        simp only [step, reading, ↓reduceIte, run_bind, run_message, at_, at']
      case foldNonce level width =>
        simp only [step, run_bind, run_message, at_, at']
      all_goals
        simp only [Op.input] at equal
        simp only [step, run_bind, run_message, at_, at', equal]
  · have quiet : op.reads = false := by simpa using reading
    cases op <;> simp [Op.reads] at quiet
    case work site level bits =>
      subst quiet
      rfl
    all_goals rfl

/-- A run gives the same result and the same state on two proofs with the same message at each
index that it reads. -/
theorem runFrom_same : ∀ (l : List (Op × ℕ)) (s : Replayer),
    (∀ j < readCount l, SameMessage proof proof' messages messages' (s.next + j)) →
    runFrom pub proof messages l s = runFrom pub proof' messages' l s
  | [], _, _ => rfl
  | x :: l, s, same => by
      have stepped : ((step pub proof messages x.2 x.1).run).run s =
          ((step pub proof' messages' x.2 x.1).run).run s :=
        step_same pub x.2 x.1 s fun reading => by
          have here := same 0 (by rw [readCount_cons, ite_eq_left reading]; omega)
          rwa [Nat.add_zero] at here
      rw [runFrom_cons, runFrom_cons, ← stepped]
      rcases found : ((step pub proof messages x.2 x.1).run).run s with ⟨_ | _, s₁⟩
      · rfl
      · have moved : s₁.next = s.next + if x.1.reads then 1 else 0 := by
          have counted := step_next pub proof messages x.2 x.1 s (by rw [found])
          rwa [found] at counted
        refine runFrom_same l s₁ fun j lt => ?_
        have later := same ((if x.1.reads then 1 else 0) + j) (by rw [readCount_cons]; omega)
        rwa [moved, Nat.add_assoc]

end Replayer

end Same

namespace Encode

/-- Data that agree on the first `n` entries give the same first `n` messages. -/
theorem place_getElem? : ∀ (l : List Op) (at_ : ℕ) (data data' : List Data) (n : ℕ),
    (∀ j < n, data[j]? = data'[j]?) → ∀ j < n, (place l at_ data)[j]? = (place l at_ data')[j]?
  | [], _, _, _, _, _, _, _ => rfl
  | op :: ops, at_, data, data', n, agree, j, lt => by
      by_cases r : reads op = true
      · cases data with
        | nil =>
            cases data' with
            | nil => rfl
            | cons d' ds' => cases agree 0 (by omega)
        | cons d ds =>
            cases data' with
            | nil => cases agree 0 (by omega)
            | cons d' ds' =>
                obtain rfl : d = d' := by simpa using agree 0 (by omega)
                simp only [place, r, ↓reduceIte]
                cases j with
                | zero => rfl
                | succ j =>
                    simp only [List.getElem?_cons_succ]
                    exact place_getElem? ops _ ds ds' (n - 1)
                      (fun i lt' => by simpa using agree (i + 1) (by omega)) j (by omega)
      · have silent : reads op = false := by simpa using r
        simp only [place, silent, Bool.false_eq_true, ↓reduceIte]
        exact place_getElem? ops at_ data data' n agree j lt

/-- The bytes of the first `n` messages are a prefix of the bytes of all messages. -/
theorem encodeFrom_take : ∀ (l : List Op) (ms : List Message) (n : ℕ),
    ∃ rest, encodeFrom ByteArray.empty l ms = encodeFrom ByteArray.empty l (ms.take n) ++ rest
  | [], _, _ => ⟨ByteArray.empty, by simp [encodeFrom]⟩
  | op :: ops, ms, n => by
      by_cases r : reads op = true
      · cases ms with
        | nil => exact ⟨ByteArray.empty, by simp [encodeFrom, r]⟩
        | cons m ms =>
            cases n with
            | zero =>
                exact ⟨encodeFrom ByteArray.empty (op :: ops) (m :: ms), by
                  simp [encodeFrom, r]⟩
            | succ n =>
                obtain ⟨rest, split⟩ := encodeFrom_take ops ms n
                refine ⟨rest, ?_⟩
                rw [List.take_succ_cons, encodeFrom_reads r, encodeFrom_reads r, split,
                  ByteArray.append_assoc]
      · have silent : reads op = false := by simpa using r
        obtain ⟨rest, split⟩ := encodeFrom_take ops ms n
        exact ⟨rest, by rw [encodeFrom_silent silent, encodeFrom_silent silent, split]⟩

/-- Each of the first `n` messages of a script ends in the bytes of the first `n` messages. -/
theorem end_le : ∀ (l : List Op) (at_ : ℕ) (ms : List Message), fitsFrom l at_ ms = true →
    ∀ (n j : ℕ) (m : Message), j < n → ms[j]? = some m →
      m.offset + m.size ≤ at_ + (encodeFrom ByteArray.empty l (ms.take n)).size
  | [], _, ms, fit, _, j, m, _, found => by
      simp only [fitsFrom, List.isEmpty_iff] at fit
      subst fit
      simp at found
  | op :: ops, at_, ms, fit, n, j, m, lt, found => by
      by_cases r : reads op = true
      · cases ms with
        | nil => simp [fitsFrom, r] at fit
        | cons m₀ ms =>
            simp only [fitsFrom, r, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at fit
            obtain ⟨⟨offset, fitm⟩, rest⟩ := fit
            have sized : m₀.size = (write op m₀).size := by
              simp only [fits, Bool.and_eq_true, beq_iff_eq] at fitm
              exact fitm.1
            cases n with
            | zero => omega
            | succ n =>
                rw [List.take_succ_cons, encodeFrom_reads r, ByteArray.size_append, ← sized]
                cases j with
                | zero =>
                    obtain rfl : m₀ = m := by simpa using found
                    omega
                | succ j =>
                    have later := end_le ops (at_ + m₀.size) ms rest n j m (by omega)
                      (by simpa using found)
                    omega
      · have silent : reads op = false := by simpa using r
        simp only [fitsFrom, silent, Bool.false_eq_true, ↓reduceIte] at fit
        rw [encodeFrom_silent silent]
        exact end_le ops at_ ms fit n j m lt found

/-- An extract that ends in a common prefix is the same for both bytes. -/
theorem extract_prefix {P R R' : ByteArray} {a b : ℕ} (le : b ≤ P.size) :
    (P ++ R).extract a b = (P ++ R').extract a b := by
  have empty (X : ByteArray) : X.extract (a - P.size) (b - P.size) = ByteArray.empty :=
    ByteArray.extract_eq_empty_iff.mpr (by omega)
  rw [ByteArray.extract_append, ByteArray.extract_append, empty R, empty R']

/-- The absorbed bytes of a message that ends in a common prefix are the same for both bytes. -/
theorem input_prefix {P R R' : ByteArray} {m : Message} (le : m.offset + m.size ≤ P.size)
    (op : Op) : op.input (P ++ R) m = op.input (P ++ R') m := by
  cases op <;> simp only [Op.input]
  case bounded key most => rw [extract_prefix (R' := R') le]
  all_goals exact extract_prefix le

end Encode

variable (pub : Public)

/-- Data with `Encode.DataFit` and other data that agree at each reading operation before `c` give
the same run of the operations before `c` on the bytes of their placed messages: the same result
and the same state. -/
theorem runFrom_placed {ops : Array Op} {data data' : List Data} (fit : Encode.DataFit ops data)
    {c : ℕ} (same : ∀ j < ((ops.toList.take c).filter Op.reads).length, data[j]? = data'[j]?) :
    runFrom pub (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray (ops.zipIdx.toList.take c) (channelStart pub) =
      runFrom pub (encodeProof ops (Encode.place ops.toList 0 data').toArray)
        (Encode.place ops.toList 0 data').toArray (ops.zipIdx.toList.take c) (channelStart pub) := by
  set n := ((ops.toList.take c).filter Op.reads).length
  have placed := Encode.place_getElem? ops.toList 0 data data' n same
  have taken : (Encode.place ops.toList 0 data).take n = (Encode.place ops.toList 0 data').take n :=
    List.ext_getElem? fun j => by
      rw [List.getElem?_take, List.getElem?_take]
      split
      · exact placed j (by assumption)
      · rfl
  obtain ⟨rest, split⟩ := Encode.encodeFrom_take ops.toList (Encode.place ops.toList 0 data) n
  obtain ⟨rest', split'⟩ := Encode.encodeFrom_take ops.toList (Encode.place ops.toList 0 data') n
  have bytes : encodeProof ops (Encode.place ops.toList 0 data).toArray =
      Encode.encodeFrom ByteArray.empty ops.toList ((Encode.place ops.toList 0 data).take n) ++
        rest := by
    unfold encodeProof
    rw [List.toList_toArray]
    exact split
  have bytes' : encodeProof ops (Encode.place ops.toList 0 data').toArray =
      Encode.encodeFrom ByteArray.empty ops.toList ((Encode.place ops.toList 0 data).take n) ++
        rest' := by
    unfold encodeProof
    rw [List.toList_toArray, taken]
    exact split'
  have fits : Encode.fitsFrom ops.toList 0 (Encode.place ops.toList 0 data) = true := by
    have whole := Encode.fit_place fit
    unfold Encode.Fit at whole
    rwa [List.toList_toArray] at whole
  refine runFrom_same pub _ _ fun j lt => ?_
  rw [channelStart_next, Nat.zero_add]
  rw [readCount_zipIdx_take] at lt
  refine ⟨by rw [List.getElem?_toArray, List.getElem?_toArray]; exact placed j lt,
    fun m found op => ?_⟩
  rw [List.getElem?_toArray] at found
  have ends := Encode.end_le ops.toList 0 _ fits n j m lt found
  rw [Nat.zero_add] at ends
  rw [bytes, bytes']
  exact Encode.input_prefix ends op

/-- Two datum functions that agree at each reading operation before `c` give the same data
`Encode.honestData` at the index of each reading operation before `c`. -/
theorem honestData_agree {ops : Array Op} {datum datum' : ℕ → Op → Data} {c : ℕ}
    (same : ∀ i < c, ∀ op, ops[i]? = some op → op.reads = true → datum i op = datum' i op) :
    ∀ j < ((ops.toList.take c).filter Op.reads).length,
      (Encode.honestData ops datum)[j]? = (Encode.honestData ops datum')[j]? := by
  intro j lt
  have inside : j < (Encode.readers ops.toList).length := by
    unfold Encode.readers
    rw [Encode.reads_fun]
    exact lt_of_lt_of_le lt
      (List.Sublist.length_le (List.Sublist.filter _ (List.take_sublist _ _)))
  obtain ⟨i, at_, count⟩ := Encode.readers_index ops.toList j (List.getElem?_eq_getElem inside)
  have reading : (Encode.readers ops.toList)[j].reads = true := by
    have member : (Encode.readers ops.toList)[j] ∈ ops.toList.filter Encode.reads :=
      List.getElem_mem inside
    rw [← Encode.reads_eq]
    exact (List.mem_filter.mp member).2
  have early : i < c := by
    by_contra late
    have le : ((ops.toList.take c).filter Op.reads).length ≤
        ((ops.toList.take i).filter Op.reads).length :=
      List.Sublist.length_le (List.Sublist.filter _ (List.take_sublist_take_left (not_lt.mp late)))
    omega
  have at' : ops[i]? = some (Encode.readers ops.toList)[j] := by
    rwa [Array.getElem?_toList] at at_
  rw [← count, Encode.honestData_at datum at' reading, Encode.honestData_at datum' at' reading,
    same i early _ at' reading]

/-- The state before `c` of the replay of the bytes of the data of `runFrom_placed`: the same state
for both data. -/
theorem stateBefore_placed {ops : Array Op} {data data' : List Data} (fit : Encode.DataFit ops data)
    {c : ℕ} (same : ∀ j < ((ops.toList.take c).filter Op.reads).length, data[j]? = data'[j]?) :
    stateBefore pub (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray ops c =
      stateBefore pub (encodeProof ops (Encode.place ops.toList 0 data').toArray)
        (Encode.place ops.toList 0 data').toArray ops c :=
  congrArg Prod.snd (runFrom_placed pub fit same)

end NightstreamFPrime.Spec.Compression.Akita.Replay
