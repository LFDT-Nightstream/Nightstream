import NightstreamFPrime.Spec.Compression.Akita.Replay.CompleteCount
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeCanonical
import NightstreamFPrime.Spec.Compression.Akita.Replay.RunProof

/-! The decoded messages of a proof are the messages of placed data (Akita revision `d50f700`;
`decode` of `Replay/Wire.lean`, `Replayer.step` of `Replay/Transcript.lean`, `NonceAtom::wire`,
`SpongePow::read_nonce`).

- `Encode.nonceOk op d`: the check of the replay on the nonce of a reading operation: a work nonce
  is canonical and below `2^(bits + 7)`, and a response nonce is canonical. `Encode.NoncesOk ops
  messages`: the message of each reading operation passes it.
- `Encode.lebLength_eq`: a canonical LEB128 nonce has the length of its shortest form.
- `placed_of_decode`: when `decode ops proof = .ok (messages, 0)` and `Encode.NoncesOk` hold, the
  data of the messages have `Encode.DataFit`, `Encode.place` of these data gives the messages
  back, and `encodeProof` of the messages is the proof. A nonce that is not canonical fits the
  script (`Encode.Fit`) but not `Encode.DataFit`, and the replay stops at it
  (`Encode.step_nonceOk`).
- `noncesOk_of_replay`: when the replay of the decoded messages has no stop, `Encode.NoncesOk`
  holds. `placed_of_replay`: a proof that decodes with no byte left and whose replay has no stop
  is `encodeProof` of the placed messages of data with `Encode.DataFit`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open Replayer

namespace Encode

/-- The check of the replay on the nonce of a reading operation: a work nonce is canonical and
below `2^(bits + 7)`, and a response nonce is canonical. -/
def nonceOk (op : Op) (d : Data) : Bool :=
  match op, d with
  | .work _ _ bits, .nonce v flag => flag && decide (v < 2 ^ (bits + 7))
  | .foldNonce .., .nonce _ flag => flag
  | _, _ => true

/-- The message of each reading operation of the script passes the nonce check of the replay. -/
def NoncesOk (ops : Array Op) (messages : Array Message) : Prop :=
  ∀ (j : ℕ) (op : Op) (m : Message), (readers ops.toList)[j]? = some op →
    messages[j]? = some m → nonceOk op m.data = true

/-- A canonical LEB128 nonce has the length of its shortest form. -/
theorem lebLength_eq {value size : ℕ} (pos : 0 < size) (small : value < 2 ^ (7 * size))
    (canon : lebCanonical value size = true) : lebLength value = size := by
  have up := Nat.size_le.mpr small
  unfold lebCanonical at canon
  simp only [Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at canon
  rcases canon with one | top
  · subst one
    unfold lebLength
    omega
  · have low : 2 ^ (7 * (size - 1)) ≤ value := by
      by_contra below
      exact top (by rw [Nat.div_eq_of_lt (not_le.mp below), Nat.zero_mod])
    have long := Nat.lt_size.mpr low
    unfold lebLength
    omega

/-- A message that fits its operation and passes the nonce check is the message of its datum at
its offset, and its datum has the honest form. -/
theorem messageOf_of_fits {op : Op} {m : Message} (fit : fits op m = true)
    (ok : nonceOk op m.data = true) :
    messageOf op m.offset m.data = m ∧ dataFits op m.data = true := by
  obtain ⟨offset, size, data⟩ := m
  cases op <;> cases data <;> simp only [fits, Bool.and_false, Bool.false_eq_true] at fit
  all_goals simp only at ok ⊢
  · simp only [write, Bool.and_eq_true, beq_iff_eq] at fit
    exact ⟨by simp only [messageOf, write, fit.1], by simpa [dataFits] using fit.2⟩
  · simp only [write, Bool.and_eq_true, beq_iff_eq] at fit
    exact ⟨by simp only [messageOf, write, fit.1], by simpa [dataFits] using fit.2⟩
  · simp only [write, Bool.and_eq_true, beq_iff_eq] at fit
    exact ⟨by simp only [messageOf, write, fit.1], by simpa [dataFits] using fit.2⟩
  · simp only [write, Bool.and_eq_true, beq_iff_eq] at fit
    exact ⟨by simp only [messageOf, write, fit.1], by simpa [dataFits] using fit.2⟩
  · simp only [write, Bool.and_eq_true, beq_iff_eq] at fit
    exact ⟨by simp only [messageOf, write, fit.1], by simpa [dataFits] using fit.2⟩
  · rename_i site level bits v flag
    simp only [nonceOk, Bool.and_eq_true, decide_eq_true_eq] at ok
    simp only [write, nonceFits, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq,
      decide_eq_true_eq, size_lebBytes] at fit
    obtain ⟨-, nonzero, ⟨⟨pos, -⟩, small⟩, canon⟩ := fit
    obtain ⟨rfl, below⟩ := ok
    refine ⟨?_, ?_⟩
    · simp only [messageOf, lebLength_eq pos small canon.symm]
    · simp [dataFits, nonzero, below]
  · rename_i level width v flag
    simp only [nonceOk] at ok
    simp only [write, nonceFits, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
      size_lebBytes] at fit
    obtain ⟨-, ⟨⟨⟨pos, -⟩, small⟩, canon⟩, below⟩ := fit
    subst ok
    refine ⟨?_, ?_⟩
    · simp only [messageOf, lebLength_eq pos small canon.symm]
    · simpa [dataFits] using below

/-- Messages that fit the script and pass the nonce checks are the placed messages of their data,
and their data have the honest form. -/
theorem place_of_fitsFrom : ∀ (ops : List Op) (at_ : ℕ) (ms : List Message),
    fitsFrom ops at_ ms = true →
    (∀ (j : ℕ) (op : Op) (m : Message), (readers ops)[j]? = some op → ms[j]? = some m →
      nonceOk op m.data = true) →
    place ops at_ (ms.map Message.data) = ms ∧ dataFitsFrom ops (ms.map Message.data) = true
  | [], _, ms, fit, _ => by
      simp only [fitsFrom, List.isEmpty_iff] at fit
      subst fit
      simp [place, dataFitsFrom]
  | op :: ops, at_, ms, fit, ok => by
      by_cases r : reads op = true
      · cases ms with
        | nil => simp [fitsFrom, r] at fit
        | cons m ms =>
            simp only [fitsFrom, r, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at fit
            obtain ⟨⟨offset, fitm⟩, fitRest⟩ := fit
            have readersCons : readers (op :: ops) = op :: readers ops := by
              simp [readers, r]
            have head := messageOf_of_fits fitm (ok 0 op m (by rw [readersCons]; rfl) rfl)
            rw [offset] at head
            obtain ⟨rest, restFit⟩ := place_of_fitsFrom ops (at_ + m.size) ms fitRest
              fun j op' m' at' found => ok (j + 1) op' m' (by rw [readersCons]; simpa using at')
                (by simpa using found)
            refine ⟨?_, ?_⟩
            · simp only [List.map_cons, place, r, ↓reduceIte, head.1, rest]
            · simp only [List.map_cons, dataFitsFrom, r, ↓reduceIte, head.2, restFit,
                Bool.and_self]
      · have silent : reads op = false := by simpa using r
        simp only [fitsFrom, silent, Bool.false_eq_true, ↓reduceIte] at fit
        have readersSilent : readers (op :: ops) = readers ops := by
          simp [readers, silent]
        obtain ⟨rest, restFit⟩ := place_of_fitsFrom ops at_ ms fit
          fun j op' m' at' found => ok j op' m' (by rw [readersSilent]; exact at') found
        exact ⟨by simp only [place, silent, Bool.false_eq_true, ↓reduceIte, rest],
          by simp only [dataFitsFrom, silent, Bool.false_eq_true, ↓reduceIte, restFit]⟩

/-- The reading operation `j` of a script is at an index `c` with `j` reading operations before
it. -/
theorem readers_index : ∀ (ops : List Op) (j : ℕ) {op : Op}, (readers ops)[j]? = some op →
    ∃ c, ops[c]? = some op ∧ ((ops.take c).filter Op.reads).length = j
  | [], j, op, at_ => by simp [readers] at at_
  | op' :: ops, j, op, at_ => by
      by_cases r : reads op' = true
      · have readersCons : readers (op' :: ops) = op' :: readers ops := by
          simp [readers, r]
        have r' : op'.reads = true := by rwa [← reads_eq]
        rw [readersCons] at at_
        cases j with
        | zero => exact ⟨0, by simpa using at_, by simp⟩
        | succ j =>
            obtain ⟨c, found, count⟩ := readers_index ops j (by simpa using at_)
            exact ⟨c + 1, by simpa using found, by simp [r', count]⟩
      · have silent : reads op' = false := by simpa using r
        have silent' : op'.reads = false := by rwa [← reads_eq]
        have readersSilent : readers (op' :: ops) = readers ops := by
          simp [readers, silent]
        rw [readersSilent] at at_
        obtain ⟨c, found, count⟩ := readers_index ops j at_
        exact ⟨c + 1, by simpa using found, by simp [silent', count]⟩

/-- A step without a stop of a reading operation passes the nonce check on the message at the
counter. -/
theorem step_nonceOk (pub : Public) (proof : ByteArray) (messages : Array Message) (i : ℕ)
    (op : Op) (s : Replayer) {m : Message} (found : messages[s.next]? = some m)
    (ran : (((step pub proof messages i op).run).run s).1 = .ok ()) (reading : op.reads = true) :
    nonceOk op m.data = true := by
  cases op with
  | work site level bits =>
      have positive : bits ≠ 0 := by simpa [Op.reads] using reading
      cases data : m.data with
      | nonce v flag =>
          simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
          split at ran
          · rename_i passes
            simpa [nonceOk] using passes
          · cases ran
      | _ => rfl
  | foldNonce level width =>
      cases data : m.data with
      | nonce v flag =>
          simp only [step, run_bind, run_message, found, data] at ran
          split at ran
          · rename_i passes
            simpa [nonceOk] using passes.1
          · cases ran
      | _ => rfl
  | _ => cases m.data <;> rfl

end Encode

/-- When the replay of the decoded messages has no stop, the message of each reading operation
passes the nonce check. -/
theorem noncesOk_of_replay {pub : Public} {ops : Array Op} {proof : ByteArray}
    {messages : Array Message} (none_ : (replay pub ops proof messages).1 = none) :
    Encode.NoncesOk ops messages := by
  intro j op m listed found
  obtain ⟨c, at_, count⟩ := Encode.readers_index ops.toList j listed
  have at' : ops[c]? = some op := by rwa [Array.getElem?_toList] at at_
  obtain ⟨before, ran⟩ := replay_step_ok pub proof messages none_ at'
  have reading : op.reads = true := by
    have member := List.mem_of_getElem? listed
    unfold Encode.readers at member
    rw [Encode.reads_fun] at member
    exact (List.mem_filter.mp member).2
  have next := stateBefore_next pub proof messages ops c before
  rw [count] at next
  rw [← next] at found
  exact Encode.step_nonceOk pub proof messages c op _ found ran reading

/-- The messages that `decode` gives on a proof with no byte left, when each nonce passes the
check of the replay, are the messages of placed data: their data have `Encode.DataFit`,
`Encode.place` gives the messages back, and `encodeProof` of the messages is the proof. -/
theorem placed_of_decode {ops : Array Op} {proof : ByteArray} {messages : Array Message}
    (decoded : decode ops proof = .ok (messages, 0)) (ok : Encode.NoncesOk ops messages) :
    Encode.DataFit ops (messages.toList.map Message.data) ∧
      (Encode.place ops.toList 0 (messages.toList.map Message.data)).toArray = messages ∧
      encodeProof ops (Encode.place ops.toList 0 (messages.toList.map Message.data)).toArray =
        proof := by
  obtain ⟨placed, fit⟩ := Encode.place_of_fitsFrom ops.toList 0 messages.toList
    (fit_of_decode decoded) fun j op m listed found => ok j op m listed (by simpa using found)
  have back : (Encode.place ops.toList 0 (messages.toList.map Message.data)).toArray =
      messages := by
    rw [placed, Array.toArray_toList]
  exact ⟨fit, back, by rw [back, encode_of_decode_zero decoded]⟩

/-- A proof that decodes with no byte left and whose replay has no stop is `encodeProof` of the
placed messages of data with `Encode.DataFit`. -/
theorem placed_of_replay {pub : Public} {ops : Array Op} {proof : ByteArray}
    {messages : Array Message} (decoded : decode ops proof = .ok (messages, 0))
    (none_ : (replay pub ops proof messages).1 = none) :
    Encode.DataFit ops (messages.toList.map Message.data) ∧
      (Encode.place ops.toList 0 (messages.toList.map Message.data)).toArray = messages ∧
      encodeProof ops (Encode.place ops.toList 0 (messages.toList.map Message.data)).toArray =
        proof :=
  placed_of_decode decoded (noncesOk_of_replay none_)

end NightstreamFPrime.Spec.Compression.Akita.Replay
