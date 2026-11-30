import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodePlace
import NightstreamFPrime.Spec.Compression.Akita.Replay.RunStop

/-! The counter of the replay and the messages that it reads from the bytes of honest data (Akita
revision `d50f700`; `Replayer.step` of `Replay/Transcript.lean`, `decode` of `Replay/Wire.lean`).

- `stateBefore_next`: after a run without a stop before the operation `c`, the counter `next` is
  the count of the reading operations before `c` (`Replayer.runFrom_next` for each run).
- `Encode.reads_eq`: `Encode.reads` is `Op.reads`. `Encode.readers_at`: the reading operation at
  `c` is the reading operation of the script with the index of this count.
- `Encode.place_data`: the data of the placed messages are the data. `honest_read` and
  `stateBefore_honest`: in the bytes of honest data, the message at the counter before a reading
  operation has the datum of this operation, fits it, and its bytes in the proof are
  `Encode.write` of it. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open Replayer

/-- The count of the reading operations among the first `c` indexed operations of a list is the
count of the reading operations among its first `c` operations. -/
theorem reads_take_zipIdx : ∀ (l : List Op) (k c : ℕ),
    (((l.zipIdx k).take c).filter (·.1.reads)).length = ((l.take c).filter Op.reads).length
  | [], _, c => by simp
  | op :: l, k, 0 => by simp
  | op :: l, k, c + 1 => by
      rw [List.zipIdx_cons, List.take_succ_cons, List.take_succ_cons, List.filter_cons,
        List.filter_cons]
      cases op.reads <;> simp [reads_take_zipIdx l (k + 1) c]

/-- Before the operation `c`, after a run without a stop, the counter of the replay is the count
of the reading operations before `c` (`Replayer.runFrom_next`). -/
theorem stateBefore_next (pub : Public) (proof : ByteArray) (messages : Array Message)
    (ops : Array Op) (c : ℕ)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) :
    (stateBefore pub proof messages ops c).next = ((ops.toList.take c).filter Op.reads).length := by
  unfold stateBefore
  rw [Replayer.runFrom_next pub proof messages _ _ before, channelStart_next, Nat.zero_add,
    Array.toList_zipIdx, reads_take_zipIdx]

namespace Encode

theorem reads_eq (op : Op) : reads op = op.reads := by
  cases op <;> rfl

theorem reads_fun : (reads : Op → Bool) = Op.reads :=
  funext reads_eq

/-- The reading operation at the index `c` is the reading operation of the script with the index
of the count of the reading operations before `c`. -/
theorem readers_at {ops : List Op} {c : ℕ} {op : Op} (at_ : ops[c]? = some op)
    (reading : op.reads = true) :
    (readers ops)[((ops.take c).filter Op.reads).length]? = some op := by
  obtain ⟨inside, same⟩ := List.getElem?_eq_some_iff.mp at_
  have split : readers ops =
      (ops.take c).filter Op.reads ++ op :: (ops.drop (c + 1)).filter Op.reads := by
    unfold readers
    conv_lhs => rw [← List.take_append_drop c ops, List.drop_eq_getElem_cons inside, same]
    rw [reads_fun, List.filter_append, List.filter_cons, reading]
    simp only [↓reduceIte]
  rw [split, List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero]

/-- The data of the placed messages of honest data are the data. -/
theorem place_data : ∀ (ops : List Op) (at_ : ℕ) (ds : List Data),
    dataFitsFrom ops ds = true → (place ops at_ ds).map Message.data = ds
  | [], _, ds, fit => by
      simp only [dataFitsFrom, List.isEmpty_iff] at fit
      simp [place, fit]
  | op :: ops, at_, ds, fit => by
      by_cases r : reads op = true
      · cases ds with
        | nil => simp [dataFitsFrom, r] at fit
        | cons d ds =>
            simp only [dataFitsFrom, r, ↓reduceIte, Bool.and_eq_true] at fit
            simp only [place, r, ↓reduceIte, List.map_cons]
            rw [place_data ops _ ds fit.2]
            rfl
      · have silent : reads op = false := by simpa using r
        simp only [dataFitsFrom, silent, Bool.false_eq_true, ↓reduceIte] at fit
        simp only [place, silent, Bool.false_eq_true, ↓reduceIte]
        exact place_data ops at_ ds fit

end Encode

/-- In the bytes of honest data, the message `j` for the count `j` of the reading operations
before the reading operation `c` has the datum `j`, fits the operation of `c`, and its bytes in
the proof are `Encode.write` of it. -/
theorem honest_read {ops : Array Op} {data : List Data} (fit : Encode.DataFit ops data) {c : ℕ}
    {op : Op} (at_ : ops[c]? = some op) (reading : op.reads = true) :
    ∃ m, (Encode.place ops.toList 0 data).toArray[((ops.toList.take c).filter Op.reads).length]? =
        some m ∧ data[((ops.toList.take c).filter Op.reads).length]? = some m.data ∧
      Encode.fits op m = true ∧
      (encodeProof ops (Encode.place ops.toList 0 data).toArray).extract m.offset
        (m.offset + m.size) = Encode.write op m := by
  obtain ⟨length, each⟩ := extract_encode (Encode.fit_place fit)
  have listed := Encode.readers_at (ops := ops.toList) (by rw [Array.getElem?_toList]; exact at_)
    reading
  have inside : ((ops.toList.take c).filter Op.reads).length <
      (Encode.place ops.toList 0 data).toArray.size := by
    rw [← length]
    exact (List.getElem?_eq_some_iff.mp listed).1
  obtain ⟨op', at', fits, bytes⟩ := each _ inside
  rw [listed] at at'
  cases at'
  refine ⟨_, Array.getElem?_eq_getElem inside, ?_, fits, bytes⟩
  have short : ((ops.toList.take c).filter Op.reads).length <
      (Encode.place ops.toList 0 data).length := by
    simpa using inside
  have mapped : data[((ops.toList.take c).filter Op.reads).length]? =
      ((Encode.place ops.toList 0 data).map Message.data)[
        ((ops.toList.take c).filter Op.reads).length]? := by
    rw [Encode.place_data ops.toList 0 data fit]
  rw [mapped, List.getElem?_map, List.getElem?_eq_getElem short]
  simp

/-- The replay of the bytes of honest data, after a run without a stop before the reading
operation `c`, reads at its counter the message with the datum of `c`: the message fits the
operation, and the bytes that the step absorbs are `Encode.write` of it. -/
theorem stateBefore_honest (pub : Public) {ops : Array Op} {data : List Data}
    (fit : Encode.DataFit ops data) {c : ℕ} {op : Op} (at_ : ops[c]? = some op)
    (reading : op.reads = true)
    (before : (runFrom pub (encodeProof ops (Encode.place ops.toList 0 data).toArray)
      (Encode.place ops.toList 0 data).toArray (ops.zipIdx.toList.take c) (channelStart pub)).1 =
        .ok ()) :
    ∃ m, (Encode.place ops.toList 0 data).toArray[(stateBefore pub
        (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray ops c).next]? = some m ∧
      data[(stateBefore pub (encodeProof ops (Encode.place ops.toList 0 data).toArray)
        (Encode.place ops.toList 0 data).toArray ops c).next]? = some m.data ∧
      Encode.fits op m = true ∧
      (encodeProof ops (Encode.place ops.toList 0 data).toArray).extract m.offset
        (m.offset + m.size) = Encode.write op m := by
  rw [stateBefore_next pub _ _ ops c before]
  exact honest_read fit at_ reading

end NightstreamFPrime.Spec.Compression.Akita.Replay
