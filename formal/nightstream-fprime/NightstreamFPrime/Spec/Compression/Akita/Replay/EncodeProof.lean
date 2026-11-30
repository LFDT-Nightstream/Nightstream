import NightstreamFPrime.Spec.Compression.Akita.Replay.Encode

/-! The byte encoder of an Akita opening proof of the pinned code (Akita revision `d50f700`) for
the byte verifier `runProof` (`Replay/RunProof.lean`), and its round trip with `decode`
(`Replay/Wire.lean`).

- `encodeProof ops messages` writes the messages of the reading operations of the script `ops` in
  order (`Encode.write`), with no byte after the last message.
- `Encode.Fit ops messages`: the messages are the messages of the reading operations of `ops`
  (`Encode.readers`) in order, each at the offset of the sum of the sizes before it, and each
  fits its operation (`Encode.fits`).
- `decode_encode`: `decode` gives the messages back with no byte left. `extract_encode`: message
  `j` is at its offset in the proof, and its bytes are `Encode.write` of the reading operation `j`
  (the replay absorbs these bytes). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Encode

/-- The bytes `out`, then the messages `ms` of the reading operations of `ops` in order. -/
def encodeFrom (out : ByteArray) : List Op → List Message → ByteArray
  | [], _ => out
  | op :: ops, ms =>
      if reads op then
        match ms with
        | [] => out
        | m :: ms => encodeFrom (out ++ write op m) ops ms
      else encodeFrom out ops ms

/-- The messages `ms` are the messages of the reading operations of `ops` from the offset `at_`. -/
def fitsFrom : List Op → ℕ → List Message → Bool
  | [], _, ms => ms.isEmpty
  | op :: ops, at_, ms =>
      if reads op then
        match ms with
        | [] => false
        | m :: ms => m.offset == at_ && fits op m && fitsFrom ops (at_ + m.size) ms
      else fitsFrom ops at_ ms

/-- The reading operations of a script in order. -/
def readers (ops : List Op) : List Op := ops.filter reads

/-- The messages are the messages of the reading operations of the script from offset 0. -/
def Fit (ops : Array Op) (messages : Array Message) : Prop :=
  fitsFrom ops.toList 0 messages.toList = true

end Encode

/-- The bytes of a proof with the messages of the reading operations of the script. -/
def encodeProof (ops : Array Op) (messages : Array Message) : ByteArray :=
  Encode.encodeFrom ByteArray.empty ops.toList messages.toList

namespace Encode

theorem encodeFrom_out (out : ByteArray) : ∀ (ops : List Op) (ms : List Message),
    encodeFrom out ops ms = out ++ encodeFrom ByteArray.empty ops ms
  | [], _ => by simp [encodeFrom]
  | op :: ops, ms => by
      by_cases r : reads op = true
      · cases ms with
        | nil => simp [encodeFrom, r]
        | cons m ms =>
            simp only [encodeFrom, r, ↓reduceIte]
            rw [encodeFrom_out (out ++ write op m) ops ms,
              encodeFrom_out (ByteArray.empty ++ write op m) ops ms]
            simp [ByteArray.append_assoc]
      · simp only [encodeFrom, r, Bool.false_eq_true, ↓reduceIte]
        exact encodeFrom_out out ops ms

theorem encodeFrom_reads {op : Op} (r : reads op = true) (ops : List Op) (m : Message)
    (ms : List Message) :
    encodeFrom ByteArray.empty (op :: ops) (m :: ms) =
      write op m ++ encodeFrom ByteArray.empty ops ms := by
  simp only [encodeFrom, r, ↓reduceIte]
  rw [encodeFrom_out, ByteArray.empty_append]

theorem encodeFrom_silent {op : Op} (r : reads op = false) (ops : List Op) (ms : List Message) :
    encodeFrom ByteArray.empty (op :: ops) ms = encodeFrom ByteArray.empty ops ms := by
  simp [encodeFrom, r]

/-- The fold of `decode` over the operations reads the messages back from their bytes. -/
theorem fold_encode (proof : ByteArray)
    (f : Array Message × ℕ → Op × ℕ → Except Malformed (Array Message × ℕ))
    (step : ∀ acc at_ op k, f (acc, at_) (op, k) = match Wire.read proof at_ op with
      | none => .error ⟨k, at_⟩
      | some none => .ok (acc, at_)
      | some (some m) => .ok (acc.push m, at_ + m.size)) :
    ∀ (ops : List Op) (k at_ : ℕ) (ms : List Message) (acc : Array Message)
      (front rest : ByteArray), front.size = at_ → fitsFrom ops at_ ms = true →
      proof = front ++ encodeFrom ByteArray.empty ops ms ++ rest →
      (ops.zipIdx k).foldlM f (acc, at_) =
        .ok (acc ++ ms.toArray, at_ + (encodeFrom ByteArray.empty ops ms).size)
  | [], k, at_, ms, acc, front, rest, sized, fit, split => by
      simp only [fitsFrom, List.isEmpty_iff] at fit
      subst fit
      simp [encodeFrom]
      rfl
  | op :: ops, k, at_, ms, acc, front, rest, sized, fit, split => by
      rw [List.zipIdx_cons, List.foldlM_cons, step]
      by_cases r : reads op = true
      · cases ms with
        | nil => simp [fitsFrom, r] at fit
        | cons m ms =>
            simp only [fitsFrom, r, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at fit
            obtain ⟨⟨offset, fitm⟩, fitRest⟩ := fit
            rw [encodeFrom_reads r] at split ⊢
            have arranged : front ++ (write op m ++ encodeFrom ByteArray.empty ops ms) ++ rest =
                front ++ write op m ++ (encodeFrom ByteArray.empty ops ms ++ rest) := by
              simp only [ByteArray.append_assoc]
            have read : Wire.read proof at_ op = some (some m) := by
              rw [split, arranged, ← sized]
              exact read_write front _ fitm (offset.trans sized.symm)
            have sizeM : m.size = (write op m).size := by
              simp only [fits, Bool.and_eq_true, beq_iff_eq] at fitm
              exact fitm.1
            have ih := fold_encode proof f step ops (k + 1) (at_ + m.size) ms (acc.push m)
              (front ++ write op m) rest (by rw [ByteArray.size_append, sized, sizeM]) fitRest
              (by rw [split]; simp only [ByteArray.append_assoc])
            rw [read]
            show (ops.zipIdx (k + 1)).foldlM f (acc.push m, at_ + m.size) = _
            rw [ih, ByteArray.size_append, ← sizeM]
            simp [Nat.add_assoc]
      · have silent : reads op = false := by simpa using r
        simp only [fitsFrom, silent, Bool.false_eq_true, ↓reduceIte] at fit
        rw [encodeFrom_silent silent] at split ⊢
        rw [read_silent proof at_ silent]
        exact fold_encode proof f step ops (k + 1) at_ ms acc front rest sized fit split

end Encode

/-- `decode` gives the messages of `Encode.Fit` back from `encodeProof`, with no byte left. -/
theorem decode_encode {ops : Array Op} {messages : Array Message} (fit : Encode.Fit ops messages) :
    decode ops (encodeProof ops messages) = .ok (messages, 0) := by
  unfold decode
  rw [← Array.foldlM_toList, Array.toList_zipIdx,
    Encode.fold_encode (encodeProof ops messages) _ (by intros; rfl) ops.toList 0 0
      messages.toList #[] ByteArray.empty ByteArray.empty ByteArray.size_empty fit
      (by simp [encodeProof])]
  simp [encodeProof]

namespace Encode

/-- Message `j` of `fitsFrom` is at its offset, and its bytes are `write` of the reading
operation `j`. -/
theorem fits_extract (proof : ByteArray) : ∀ (ops : List Op) (at_ : ℕ) (ms : List Message)
    (front rest : ByteArray), front.size = at_ → fitsFrom ops at_ ms = true →
    proof = front ++ encodeFrom ByteArray.empty ops ms ++ rest →
    (readers ops).length = ms.length ∧ ∀ j (inside : j < ms.length), ∃ op,
      (readers ops)[j]? = some op ∧ fits op ms[j] = true ∧
        proof.extract ms[j].offset (ms[j].offset + ms[j].size) = write op ms[j]
  | [], at_, ms, front, rest, sized, fit, split => by
      simp only [fitsFrom, List.isEmpty_iff] at fit
      subst fit
      simp [readers]
  | op :: ops, at_, ms, front, rest, sized, fit, split => by
      by_cases r : reads op = true
      · cases ms with
        | nil => simp [fitsFrom, r] at fit
        | cons m ms =>
            simp only [fitsFrom, r, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at fit
            obtain ⟨⟨offset, fitm⟩, fitRest⟩ := fit
            rw [encodeFrom_reads r] at split
            have sizeM : m.size = (write op m).size := by
              simp only [fits, Bool.and_eq_true, beq_iff_eq] at fitm
              exact fitm.1
            obtain ⟨length, each⟩ := fits_extract proof ops (at_ + m.size) ms
              (front ++ write op m) rest (by rw [ByteArray.size_append, sized, sizeM]) fitRest
              (by rw [split]; simp only [ByteArray.append_assoc])
            have readersCons : readers (op :: ops) = op :: readers ops := by
              simp [readers, r]
            refine ⟨by rw [readersCons, List.length_cons, length, List.length_cons], ?_⟩
            intro j inside
            rw [readersCons]
            cases j with
            | zero =>
                refine ⟨op, rfl, fitm, ?_⟩
                have arranged : front ++ (write op m ++ encodeFrom ByteArray.empty ops ms) ++ rest =
                    front ++ write op m ++ (encodeFrom ByteArray.empty ops ms ++ rest) := by
                  simp only [ByteArray.append_assoc]
                simp only [List.getElem_cons_zero]
                rw [split, arranged, offset, ← sized, sizeM]
                exact extract_mid front (write op m) _
            | succ j =>
                obtain ⟨op', at', fit', bytes'⟩ := each j (by simpa using inside)
                exact ⟨op', by simpa using at', by simpa using fit', by simpa using bytes'⟩
      · have silent : reads op = false := by simpa using r
        simp only [fitsFrom, silent, Bool.false_eq_true, ↓reduceIte] at fit
        rw [encodeFrom_silent silent] at split
        have readersSilent : readers (op :: ops) = readers ops := by
          simp [readers, silent]
        rw [readersSilent]
        exact fits_extract proof ops at_ ms front rest sized fit split

end Encode

/-- For `Encode.Fit`, the messages are the messages of the reading operations in order, and the
bytes of message `j` in `encodeProof` are `Encode.write` of the reading operation `j`. -/
theorem extract_encode {ops : Array Op} {messages : Array Message}
    (fit : Encode.Fit ops messages) :
    (Encode.readers ops.toList).length = messages.size ∧
      ∀ j (inside : j < messages.size), ∃ op, (Encode.readers ops.toList)[j]? = some op ∧
        Encode.fits op messages[j] = true ∧
        (encodeProof ops messages).extract messages[j].offset
          (messages[j].offset + messages[j].size) = Encode.write op messages[j] := by
  obtain ⟨length, each⟩ := Encode.fits_extract (encodeProof ops messages) ops.toList 0
    messages.toList ByteArray.empty ByteArray.empty ByteArray.size_empty fit
    (by simp [encodeProof])
  refine ⟨by simpa using length, fun j inside => ?_⟩
  obtain ⟨op, at_, fitm, bytes⟩ := each j (by simpa using inside)
  exact ⟨op, at_, by simpa using fitm, by simpa using bytes⟩

/-- The payload of a `.bounded` message whose slice is its bytes: the bytes after its length (the
bytes that the replay absorbs after the length word). -/
theorem extract_payload {E : ByteArray} {m : Message} {key : Key} {most : ℕ} {v : ByteArray}
    (slice : E.extract m.offset (m.offset + m.size) = Encode.write (.bounded key most) m)
    (data : m.data = .bytes v) (fit : Encode.fits (.bounded key most) m = true) :
    E.extract (m.offset + 4) (m.offset + m.size) = v ∧ m.size - 4 = v.size := by
  obtain ⟨offset, size, data'⟩ := m
  simp only at data slice ⊢
  subst data
  simp only [Encode.fits, Encode.write, Bool.and_eq_true, beq_iff_eq, ByteArray.size_append,
    Encode.size_leBytes] at fit
  obtain ⟨rfl, -⟩ := fit
  simp only [Encode.write] at slice
  have nested := ByteArray.extract_extract (a := E) (i := offset) (j := offset + (4 + v.size))
    (k := 4) (l := 4 + v.size)
  rw [Nat.min_self, slice] at nested
  refine ⟨?_, by omega⟩
  rw [← nested]
  exact ByteArray.extract_append_eq_right (Encode.size_leBytes 4 v.size).symm
    (by rw [Encode.size_leBytes])

end NightstreamFPrime.Spec.Compression.Akita.Replay
