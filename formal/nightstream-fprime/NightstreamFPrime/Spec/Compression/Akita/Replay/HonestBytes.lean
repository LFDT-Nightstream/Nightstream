import NightstreamFPrime.Spec.Compression.Akita.Replay.CompletePlaced
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace
import NightstreamFPrime.Spec.Compression.Akita.Replay.Rows

/-! The data of the reading operations of a script from a datum for each operation, and the
replay of their bytes (Akita revision `d50f700`; `decode` of `Replay/Wire.lean`,
`Replayer.step` of `Replay/Transcript.lean`, `encodeProof` of `Replay/EncodeProof.lean`).

- `Encode.dataOf datum l` is the datum `datum c op` of each reading operation `op` at the index `c`
  of `l`, in order, and `Encode.honestData ops datum` is it for a script. `dataFit_honestData`:
  it has `Encode.DataFit` when each datum fits its operation. `honestData_at`: the datum of the
  reading operation `c` is at the count of the reading operations before `c`.
- `stateBefore_honestData`: on the bytes of these data, after a run without a stop before the
  reading operation `c`, the message at the counter of the replay has the datum `datum c op`.
- `core_honestData`: the step of the reading operation `c` stores the datum `datum c op` in the
  core of the state (`store`).
- `Encode.inputOf op d` is the bytes that the step of the reading operation `op` absorbs for a
  message with the datum `d` (`Op.input`). `input_honest`: in the bytes of placed data, the
  absorbed bytes of each reading operation are `inputOf` of its datum.
- `stateBefore_alike_of_data`: two lists of data with `Encode.DataFit` that agree before the
  datum of the operation `c` give alike states before `c`, on runs without a stop
  (`run_alike_of_inputs`). `stateBefore_alike_honest`: the form for `honestData`, when the data
  agree at each reading operation before `c`.
- `stageAt ops c`: the stage of the operation `c`, the count of the works before it.
- `fqOf`, `extOf`: the canonical words of `Z_q` and of `E` with `Degree2 E`. `into_extOf`:
  `Ext.into` is onto `E` for each `Degree2 E`, with no other condition on `E`. `ringWords`: the
  canonical words of the coefficients of ring elements in the order of `ringOf`, and
  `ringOf_ringWords`: `ringOf` reads them back. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open Replayer

namespace Encode

/-- The data of the reading operations of the indexed operations `l` in order: the datum
`datum c op` of the operation `op` at the index `c`. -/
def dataOf (datum : ℕ → Op → Data) : List (Op × ℕ) → List Data
  | [] => []
  | x :: l => if reads x.1 then datum x.2 x.1 :: dataOf datum l else dataOf datum l

/-- The data of the reading operations of the script `ops` from the datum `datum c op` of each
operation. -/
def honestData (ops : Array Op) (datum : ℕ → Op → Data) : List Data :=
  dataOf datum ops.toList.zipIdx

theorem dataFitsFrom_dataOf (datum : ℕ → Op → Data) : ∀ (l : List Op) (k : ℕ),
    (∀ i op, l[i]? = some op → reads op = true → dataFits op (datum (k + i) op) = true) →
    dataFitsFrom l (dataOf datum (l.zipIdx k)) = true
  | [], _, _ => rfl
  | op :: l, k, fit => by
      have rest : ∀ i op', l[i]? = some op' → reads op' = true →
          dataFits op' (datum (k + 1 + i) op') = true := fun i op' at_ r => by
        have shifted := fit (i + 1) op' (by simpa using at_) r
        rwa [show k + (i + 1) = k + 1 + i by omega] at shifted
      rw [List.zipIdx_cons]
      by_cases r : reads op = true
      · simp only [dataOf, r, ↓reduceIte, dataFitsFrom, Bool.and_eq_true]
        exact ⟨by simpa using fit 0 op rfl r, dataFitsFrom_dataOf datum l (k + 1) rest⟩
      · have silent : reads op = false := by simpa using r
        simp only [dataOf, silent, Bool.false_eq_true, ↓reduceIte, dataFitsFrom]
        exact dataFitsFrom_dataOf datum l (k + 1) rest

/-- The data of a script have `Encode.DataFit` when the datum of each reading operation fits it. -/
theorem dataFit_honestData {ops : Array Op} {datum : ℕ → Op → Data}
    (fit : ∀ c op, ops[c]? = some op → op.reads = true → dataFits op (datum c op) = true) :
    DataFit ops (honestData ops datum) := by
  unfold DataFit honestData
  refine dataFitsFrom_dataOf datum ops.toList 0 fun i op at_ r => ?_
  rw [Nat.zero_add]
  exact fit i op (by rwa [Array.getElem?_toList] at at_) (by rwa [← reads_eq])

theorem dataOf_at (datum : ℕ → Op → Data) : ∀ (l : List Op) (k c : ℕ) {op : Op},
    l[c]? = some op → op.reads = true →
    (dataOf datum (l.zipIdx k))[((l.take c).filter Op.reads).length]? = some (datum (k + c) op)
  | [], _, _, _, at_, _ => by simp at at_
  | op' :: l, k, 0, op, at_, r => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at at_
      subst at_
      rw [List.zipIdx_cons]
      simp [dataOf, reads_eq, r]
  | op' :: l, k, c + 1, op, at_, r => by
      have ih := dataOf_at datum l (k + 1) c (by simpa using at_) r
      rw [show k + 1 + c = k + (c + 1) by omega] at ih
      rw [List.zipIdx_cons, List.take_succ_cons, List.filter_cons]
      by_cases r' : op'.reads = true
      · simp only [dataOf, reads_eq, r', ↓reduceIte, List.length_cons,
          List.getElem?_cons_succ]
        exact ih
      · have silent : op'.reads = false := by simpa using r'
        simp only [dataOf, reads_eq, silent, Bool.false_eq_true, ↓reduceIte]
        exact ih

/-- The datum of the reading operation `c` is at the count of the reading operations before
`c`. -/
theorem honestData_at {ops : Array Op} (datum : ℕ → Op → Data) {c : ℕ} {op : Op}
    (at_ : ops[c]? = some op) (reading : op.reads = true) :
    (honestData ops datum)[((ops.toList.take c).filter Op.reads).length]? = some (datum c op) := by
  have found := dataOf_at datum ops.toList 0 c (by rw [Array.getElem?_toList]; exact at_) reading
  rwa [Nat.zero_add] at found

end Encode

/-- The replay of the bytes of the data `honestData ops datum`, after a run without a stop before
the reading operation `c`, reads at its counter the message with the datum `datum c op`: the
message fits the operation, and the bytes that the step absorbs are `Encode.write` of it. -/
theorem stateBefore_honestData (pub : Public) {ops : Array Op} {datum : ℕ → Op → Data}
    (fit : Encode.DataFit ops (Encode.honestData ops datum)) {c : ℕ} {op : Op}
    (at_ : ops[c]? = some op) (reading : op.reads = true)
    (before : (runFrom pub (encodeProof ops
      (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
      (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray
      (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    ∃ m, (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray[(stateBefore pub
        (encodeProof ops (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray ops c).next]? =
        some m ∧ m.data = datum c op ∧ Encode.fits op m = true ∧
      (encodeProof ops (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray).extract
        m.offset (m.offset + m.size) = Encode.write op m := by
  obtain ⟨m, found, data, fits, bytes⟩ := stateBefore_honest pub fit at_ reading before
  rw [stateBefore_next pub _ _ ops c before, Encode.honestData_at datum at_ reading] at data
  exact ⟨m, found, (Option.some.inj data).symm, fits, bytes⟩

/-- The step of the reading operation `c` on the bytes of `honestData ops datum`, after a run
without a stop up to and with `c`, stores the datum `datum c op` in the core of the state
(`store`). -/
theorem core_honestData (pub : Public) {ops : Array Op} {datum : ℕ → Op → Data}
    (fit : Encode.DataFit ops (Encode.honestData ops datum)) {c : ℕ} {op : Op}
    (at_ : ops[c]? = some op) (reading : op.reads = true)
    (ran : (runFrom pub (encodeProof ops
      (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
      (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray
      (ops.zipIdx.toList.take (c + 1)) (channelStart pub)).1 = .ok ()) :
    core (stateBefore pub (encodeProof ops
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray ops (c + 1)) =
      store op (datum c op) (core (stateBefore pub (encodeProof ops
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray ops c)) := by
  obtain ⟨stepped, after⟩ := stateBefore_succ pub _ _ ops at_ ran
  have before := runFrom_take_ok pub _ _ _ c _ ran
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ c)] at before
  obtain ⟨m, found, datum', -, -⟩ := stateBefore_honestData pub fit at_ reading before
  obtain ⟨m', found', -, cored⟩ := step_read pub _ _ c op _ reading stepped
  rw [found] at found'
  cases found'
  rw [after, cored, datum']

namespace Encode

/-- The bytes that the step of the reading operation `op` absorbs for a message with the datum
`d`: the length and the padded bytes of the payload of `z`, a nonce as one word, and otherwise the
bytes of the message (`Op.input`). -/
def inputOf (op : Op) (d : Data) : ByteArray :=
  match op, d with
  | .bounded .., .bytes v => le64 v.size ++ wordPadded v
  | .work .., .nonce v _ => le64 v
  | .foldNonce .., .nonce v _ => le64 v
  | op, d => write op ⟨0, 0, d⟩

/-- The absorbed bytes of a message that fits its reading operation and whose bytes in the proof
are `write` of it are `inputOf` of its datum. -/
theorem input_of_write {proof : ByteArray} {op : Op} {m : Message} (fit : fits op m = true)
    (bytes : proof.extract m.offset (m.offset + m.size) = write op m) :
    op.input proof m = inputOf op m.data := by
  obtain ⟨offset, size, data⟩ := m
  cases op with
  | fields key count =>
      show proof.extract offset (offset + size) = _
      rw [bytes]
      cases data <;> rfl
  | exts key count =>
      show proof.extract offset (offset + size) = _
      rw [bytes]
      cases data <;> rfl
  | integer key =>
      show proof.extract offset (offset + size) = _
      rw [bytes]
      cases data <;> rfl
  | digest key =>
      show proof.extract offset (offset + size) = _
      rw [bytes]
      cases data <;> rfl
  | bounded key most =>
      cases data with
      | bytes v =>
          obtain ⟨payload, sized⟩ := extract_payload bytes rfl fit
          simp only at payload sized
          simp only [Op.input, inputOf, payload, sized]
      | _ => simp [fits] at fit
  | work site level bits =>
      cases data with
      | nonce v flag => rfl
      | _ => simp [fits] at fit
  | foldNonce level width =>
      cases data with
      | nonce v flag => rfl
      | _ => simp [fits] at fit
  | _ => simp [fits] at fit

end Encode

section Placed

variable {ops : Array Op}

/-- In the bytes of placed data with `Encode.DataFit`, the bytes that the step of the reading
operation `c` absorbs for its message are `inputOf` of its datum. -/
theorem input_honest {data : List Data} (fit : Encode.DataFit ops data) {c : ℕ} {op : Op}
    (at_ : ops[c]? = some op) (reading : op.reads = true) :
    ∃ d, data[((ops.toList.take c).filter Op.reads).length]? = some d ∧
      inputAt (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray op ((ops.toList.take c).filter Op.reads).length =
        Encode.inputOf op d := by
  obtain ⟨m, found, datum, fits, bytes⟩ := honest_read fit at_ reading
  refine ⟨m.data, datum, ?_⟩
  unfold inputAt
  rw [found]
  exact Encode.input_of_write fits bytes

theorem readCount_zipIdx_take (c : ℕ) :
    readCount (ops.zipIdx.toList.take c) = ((ops.toList.take c).filter Op.reads).length := by
  unfold readCount
  rw [Array.toList_zipIdx, reads_take_zipIdx]

/-- Two lists of data with `Encode.DataFit` that agree at each reading operation before `c` have
the same absorbed bytes before `c`. -/
theorem inputs_placed_eq {data data' : List Data} (fit : Encode.DataFit ops data)
    (fit' : Encode.DataFit ops data') : ∀ c : ℕ,
    (∀ j < ((ops.toList.take c).filter Op.reads).length, data[j]? = data'[j]?) →
    inputsFrom (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray (ops.zipIdx.toList.take c) 0 =
      inputsFrom (encodeProof ops (Encode.place ops.toList 0 data').toArray)
        (Encode.place ops.toList 0 data').toArray (ops.zipIdx.toList.take c) 0
  | 0, _ => by simp [inputsFrom]
  | c + 1, same => by
      have before : ∀ j < ((ops.toList.take c).filter Op.reads).length, data[j]? = data'[j]? :=
        fun j lt => same j (lt_of_lt_of_le lt (List.Sublist.length_le
          (List.Sublist.filter _ (List.take_sublist_take_left (Nat.le_succ c)))))
      have ih := inputs_placed_eq fit fit' c before
      rcases lt_or_ge c ops.size with inside | outside
      · have at_ : ops[c]? = some ops[c] := Array.getElem?_eq_getElem inside
        have entry : ops.zipIdx.toList[c]? = some (ops[c], c) := by
          rw [Array.getElem?_toList, Array.getElem?_zipIdx, at_]
          simp
        rw [List.take_add_one, entry, Option.toList_some, inputsFrom_append, inputsFrom_append, ih,
          Nat.zero_add, readCount_zipIdx_take c]
        congr 1
        simp only [inputsFrom, List.append_nil]
        by_cases reading : ops[c].reads = true
        · obtain ⟨d, at₁, input⟩ := input_honest fit at_ reading
          obtain ⟨d', at₂, input'⟩ := input_honest fit' at_ reading
          have count : ((ops.toList.take (c + 1)).filter Op.reads).length =
              ((ops.toList.take c).filter Op.reads).length + 1 := by
            rw [List.take_add_one, Array.getElem?_toList, at_, Option.toList_some, List.filter_append,
              List.length_append]
            simp [reading]
          have agree := same _ (by rw [count]; exact Nat.lt_succ_self _)
          rw [at₁, at₂] at agree
          cases agree
          simp only [reading, ↓reduceIte, input, input']
        · simp [reading]
      · have whole : ∀ n, c ≤ n → ops.zipIdx.toList.take n = ops.zipIdx.toList := fun n le =>
          List.take_of_length_le (by simp; omega)
        rw [whole (c + 1) (by omega), ← whole c le_rfl]
        exact ih

/-- Two lists of data with `Encode.DataFit` that agree at each reading operation before `c` give
alike states of the replay before `c`, on runs of their bytes without a stop before `c`. -/
theorem stateBefore_alike_of_data (pub : Public) {data data' : List Data}
    (fit : Encode.DataFit ops data) (fit' : Encode.DataFit ops data') {c : ℕ}
    (same : ∀ j < ((ops.toList.take c).filter Op.reads).length, data[j]? = data'[j]?)
    (ran : (runFrom pub (encodeProof ops (Encode.place ops.toList 0 data).toArray)
      (Encode.place ops.toList 0 data).toArray (ops.zipIdx.toList.take c) (channelStart pub)).1 =
        .ok ())
    (ran' : (runFrom pub (encodeProof ops (Encode.place ops.toList 0 data').toArray)
      (Encode.place ops.toList 0 data').toArray (ops.zipIdx.toList.take c) (channelStart pub)).1 =
        .ok ()) :
    Alike (stateBefore pub (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray ops c)
      (stateBefore pub (encodeProof ops (Encode.place ops.toList 0 data').toArray)
        (Encode.place ops.toList 0 data').toArray ops c) := by
  have faithful := Faithful.take _ 0 c (decode_faithful (decode_encode_place fit)
    (decode_encode_place fit'))
  exact run_alike_of_inputs pub _ _ _ _ _ _ _ (Alike.refl _) rfl ran ran' faithful
    (inputs_placed_eq fit fit' c same)

/-- The form of `stateBefore_alike_of_data` for `honestData`: two datum functions that agree at
each reading operation before `c`. -/
theorem stateBefore_alike_honest (pub : Public) {datum datum' : ℕ → Op → Data}
    (fit : Encode.DataFit ops (Encode.honestData ops datum))
    (fit' : Encode.DataFit ops (Encode.honestData ops datum')) {c : ℕ}
    (same : ∀ i < c, ∀ op, ops[i]? = some op → op.reads = true → datum i op = datum' i op)
    (ran : (runFrom pub (encodeProof ops
      (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
      (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray
      (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ())
    (ran' : (runFrom pub (encodeProof ops
      (Encode.place ops.toList 0 (Encode.honestData ops datum')).toArray)
      (Encode.place ops.toList 0 (Encode.honestData ops datum')).toArray
      (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    Alike (stateBefore pub (encodeProof ops
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray)
        (Encode.place ops.toList 0 (Encode.honestData ops datum)).toArray ops c)
      (stateBefore pub (encodeProof ops
        (Encode.place ops.toList 0 (Encode.honestData ops datum')).toArray)
        (Encode.place ops.toList 0 (Encode.honestData ops datum')).toArray ops c) := by
  refine stateBefore_alike_of_data pub fit fit' (fun j lt => ?_) ran ran'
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

end Placed

section Stages

/-- The stage of the operation `c` of a script: the count of the works before it. The stage `k`
is the operations after the work of the stage `k - 1` up to and with the work of the stage `k`. -/
def stageAt (ops : List Op) (c : ℕ) : ℕ := ((ops.take c).filter isWork).length

theorem stageAt_mono (ops : List Op) {i c : ℕ} (le : i ≤ c) : stageAt ops i ≤ stageAt ops c :=
  List.Sublist.length_le (List.Sublist.filter _ (List.take_sublist_take_left le))

end Stages

section Words

/-- The canonical word of an element of `Z_q`. -/
def fqOf (a : Zq) : Fq := Fq.ofNat a.val

theorem toZq_fqOf (a : Zq) : (fqOf a).toZq = a := by
  rw [fqOf, Fq.toZq_ofNat, ZMod.natCast_zmod_val]

theorem canonical_fqOf (a : Zq) : Encode.canonical (fqOf a) = true :=
  decide_eq_true (Fq.ofNat_canonical _)

variable {E : Type} [CommRing E] [Algebra Zq E] [Degree2 E]

/-- The canonical element of `Ext` with the coordinates of `z` in the basis `(1, u)`. -/
def extOf (z : E) : Ext := ⟨fqOf (Degree2.re z), fqOf (Degree2.im z)⟩

/-- `Ext.into` is onto `E` for each `E` with `Degree2 E`: `extOf z` is a canonical preimage of
`z`. -/
theorem into_extOf (z : E) : (extOf z).into = z := by
  have coords : (extOf z).toE = Degree2.coords z := by
    ext
    · exact toZq_fqOf _
    · exact toZq_fqOf _
  rw [Ext.into, coords, AlgEquiv.symm_apply_apply]

theorem canonical_extOf (z : E) :
    Encode.canonical (extOf z).c0 = true ∧ Encode.canonical (extOf z).c1 = true :=
  ⟨canonical_fqOf _, canonical_fqOf _⟩

/-- The coefficient `i` of a ring element, and 0 for the degree 0. -/
noncomputable def coeffOf {d : ℕ} (x : Rq d) (i : ℕ) : Zq :=
  if h : d = 0 then 0 else @coeff d ⟨h⟩ x i

/-- The canonical words of the coefficients of the ring elements `v 0, v 1, …`, `d` words for
each in the order of `ringOf`, as `count` words. -/
noncomputable def ringWords (d : ℕ) (v : ℕ → Rq d) (count : ℕ) : Array Fq :=
  Array.ofFn (n := count) fun i => fqOf (coeffOf (v (i.val / d)) (i.val % d))

theorem size_ringWords (d : ℕ) (v : ℕ → Rq d) (count : ℕ) : (ringWords d v count).size = count :=
  Array.size_ofFn

theorem canonical_ringWords (d : ℕ) (v : ℕ → Rq d) (count : ℕ) :
    (ringWords d v count).all Encode.canonical = true := by
  rw [Array.all_eq_true]
  intro i inside
  simp only [ringWords, Array.getElem_ofFn]
  exact canonical_fqOf _

/-- `ringOf` reads the ring element `v r` back from `ringWords`, when its words are among the
`count` words. -/
theorem ringOf_ringWords {d : ℕ} [NeZero d] (v : ℕ → Rq d) {count r : ℕ}
    (fits : d * (r + 1) ≤ count) : ringOf d (ringWords d v count) r = v r := by
  have positive : 0 < d := Nat.pos_of_ne_zero (NeZero.ne d)
  refine ext_coeff fun i small => ?_
  rw [ringOf, coeff_ofCoeffs _ small]
  have inside : d * r + i < count := by rw [Nat.mul_succ] at fits; omega
  have entry : (chunk d (ringWords d v count) r).getD i Fq.zero = fqOf (coeffOf (v r) i) := by
    unfold chunk
    rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, Array.getElem?_extract]
    simp only [size_ringWords]
    rw [ite_eq_left (by rw [Nat.min_eq_left fits]; rw [Nat.mul_succ]; omega),
      Array.getElem?_eq_getElem (by rw [size_ringWords]; exact inside)]
    simp only [ringWords, Array.getElem_ofFn, Option.getD_some, Nat.mul_add_div positive,
      Nat.div_eq_of_lt small, Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt small]
  rw [entry, toZq_fqOf, coeffOf, dite_eq_right (NeZero.ne d)]

end Words

end NightstreamFPrime.Spec.Compression.Akita.Replay
