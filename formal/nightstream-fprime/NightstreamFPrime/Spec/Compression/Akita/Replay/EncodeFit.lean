import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeProof
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeGolomb

/-! The predicates of the byte encoder of an Akita opening proof (Akita revision `d50f700`) are
not vacuous.

- `fit_of_decode`: the messages that `decode` gives on a proof fit the script (`Encode.Fit`), so
  `decode_encode` applies to them. `Encode.read_fits`: each message of `Wire.read` fits its
  operation at its offset; `Encode.leb_fits`: `Wire.leb` gives a nonce of `Encode.nonceFits`.
- `Encode.fit_integer`: a closed instance of `Encode.Fit` for a script with one reading operation.
- `Golomb.fits_zero`: the zero response fits each parameter set whose byte budget takes
  `count·(rice + 1)` bits; `Golomb.fits_zero_closed` is a closed instance. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Encode

theorem foldlM_push_size {g : ℕ → Option Fq} : ∀ (l : List ℕ) (acc v : Array Fq),
    l.foldlM (fun values i => (g i).map values.push) acc = some v → v.size = acc.size + l.length
  | [], acc, v, h => by
      simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at h
      subst h
      simp
  | i :: l, acc, v, h => by
      rw [List.foldlM_cons] at h
      cases hg : g i with
      | none => simp [hg] at h
      | some a =>
          simp only [hg, Option.map_some, Option.bind_eq_bind, Option.bind_some] at h
          rw [foldlM_push_size l (acc.push a) v h, Array.size_push, List.length_cons]
          omega

theorem fields_size {p : ByteArray} {at_ count : ℕ} {v : Array Fq}
    (decoded : Wire.fields p at_ count = some v) : v.size = count := by
  unfold Wire.fields at decoded
  split at decoded
  · cases decoded
  · have size := foldlM_push_size _ _ _ decoded
    simpa using size

theorem number_lt (p : ByteArray) (at_ k : ℕ) : Wire.number p at_ k < 2 ^ (8 * k) := by
  have power : (2 : ℕ) ^ (8 * k) = 256 ^ k := by rw [pow_mul]; norm_num
  rw [power]
  unfold Wire.number
  generalize hg : (fun i => (p.get! (at_ + i)).toNat) = g
  have bound : ∀ i, g i < 256 := fun i => by rw [← hg]; exact UInt8.toNat_lt _
  have shape : (List.range k).foldr (fun i acc => acc * 256 + (p.get! (at_ + i)).toNat) 0 =
      (List.range k).foldr (fun i acc => acc * 256 + g i) 0 := by rw [← hg]
  rw [shape]
  clear shape hg power
  induction k with
  | zero => simp
  | succ k ih =>
      simp only [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil]
      rw [foldr_base, List.length_range, Nat.zero_mul, Nat.zero_add, pow_succ]
      have room : g k * 256 ^ k + 256 ^ k ≤ 256 * 256 ^ k := by
        rw [← Nat.succ_mul]
        exact Nat.mul_le_mul_right _ (bound k)
      omega

theorem leb_go_fits (p : ByteArray) (at_ most : ℕ) (d : ℕ) : ∀ (i val : ℕ), most - i = d →
    val < 2 ^ (7 * i) → ∀ {value size : ℕ} {flag : Bool},
      Wire.leb.go p at_ most i val = some (value, size, flag) →
      nonceFits most value size flag = true := by
  induction d with
  | zero =>
      intro i val gap small value size flag h
      rw [Wire.leb.go, ite_eq_right (by omega)] at h
      cases h
  | succ d ih =>
      intro i val gap small value size flag h
      rw [Wire.leb.go, ite_eq_left (by omega)] at h
      split at h
      · generalize hb : (p.get! (at_ + i)).toNat = b at h
        have low : b % 128 + 1 ≤ 128 := Nat.mod_lt _ (by norm_num)
        have room : b % 128 * 2 ^ (7 * i) + 2 ^ (7 * i) ≤ 128 * 2 ^ (7 * i) := by
          rw [← Nat.succ_mul]
          exact Nat.mul_le_mul_right _ low
        have power : 2 ^ (7 * (i + 1)) = 128 * 2 ^ (7 * i) := by
          rw [show 7 * (i + 1) = 7 * i + 7 by ring, pow_add]
          ring
        have step : val + b % 128 * 2 ^ (7 * i) < 2 ^ (7 * (i + 1)) := by
          rw [power]
          omega
        simp only at h
        split at h
        · rename_i last
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          have top : (val + b % 128 * 2 ^ (7 * i)) / 2 ^ (7 * i) % 128 = b := by
            rw [Nat.add_mul_div_right _ _ (Nat.pos_of_ne_zero (by positivity)),
              Nat.div_eq_of_lt small, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt last]
          simp only [nonceFits, lebCanonical, Nat.add_sub_cancel, top, Bool.and_eq_true,
            decide_eq_true_eq, beq_iff_eq]
          refine ⟨⟨⟨by omega, by omega⟩, step⟩, ?_⟩
          cases i <;> simp
        · exact ih (i + 1) _ (by omega) step h
      · cases h

theorem leb_fits {p : ByteArray} {at_ most value size : ℕ} {flag : Bool}
    (decoded : Wire.leb p at_ most = some (value, size, flag)) :
    nonceFits most value size flag = true := by
  unfold Wire.leb at decoded
  exact leb_go_fits p at_ most (most - 0) 0 0 rfl (by norm_num) decoded

/-- Each message of `Wire.read` is at its offset and fits its operation. -/
theorem read_fits {p : ByteArray} {at_ : ℕ} {op : Op} {m : Message}
    (read : Wire.read p at_ op = some (some m)) :
    m.offset = at_ ∧ reads op = true ∧ fits op m = true := by
  cases op with
  | fields key count =>
      simp only [Wire.read, Option.map_eq_some_iff, Option.some.injEq] at read
      obtain ⟨v, decoded, rfl⟩ := read
      have size := fields_size decoded
      have canon := fields_canonical decoded
      refine ⟨rfl, rfl, ?_⟩
      simp only [fits, write, Bool.and_eq_true, beq_iff_eq]
      refine ⟨by rw [size_fieldBytes, size], size, ?_⟩
      rw [Array.all_eq_true]
      intro i lt
      simpa [canonical] using canon _ (Array.getElem_mem lt)
  | exts key count =>
      simp only [Wire.read, Option.map_eq_some_iff, Option.some.injEq] at read
      obtain ⟨w, decoded, rfl⟩ := read
      simp only [Wire.exts, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
        Option.some.injEq] at decoded
      obtain ⟨values, flatDecoded, rfl⟩ := decoded
      have size := fields_size flatDecoded
      have canon := fields_canonical flatDecoded
      refine ⟨rfl, rfl, ?_⟩
      simp only [fits, write, Bool.and_eq_true, beq_iff_eq, Array.all_eq_true]
      refine ⟨by rw [size_extBytes, Array.size_map, Array.size_range],
        by rw [Array.size_map, Array.size_range], fun i lt => ?_⟩
      simp only [Array.size_map, Array.size_range] at lt
      simp only [Array.getElem_map, Array.getElem_range, canonical, decide_eq_true_eq]
      rw [getElem!_pos values (2 * i) (by omega), getElem!_pos values (2 * i + 1) (by omega)]
      exact ⟨canon _ (Array.getElem_mem _), canon _ (Array.getElem_mem _)⟩
  | integer key =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · simp only [Option.some.injEq] at read
        subst read
        refine ⟨rfl, rfl, ?_⟩
        simp only [fits, write, Bool.and_eq_true, beq_iff_eq, size_leBytes, decide_eq_true_eq]
        exact ⟨trivial, number_lt p at_ 16⟩
  | digest key =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · rename_i room
        simp only [Option.some.injEq] at read
        subst read
        refine ⟨rfl, rfl, ?_⟩
        simp only [fits, write, Bool.and_eq_true, beq_iff_eq, ByteArray.size_extract]
        omega
  | bounded key most =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · split at read
        · cases read
        · rename_i room bounds
          simp only [Option.some.injEq] at read
          subst read
          refine ⟨rfl, rfl, ?_⟩
          have small := number_lt p at_ 4
          simp only [fits, write, Bool.and_eq_true, beq_iff_eq, ByteArray.size_append,
            size_leBytes, ByteArray.size_extract, decide_eq_true_eq]
          omega
  | work site level bits =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · rename_i nonzero
        simp only [Option.map_eq_some_iff, Option.some.injEq] at read
        obtain ⟨⟨value, size, flag⟩, decoded, rfl⟩ := read
        refine ⟨rfl, by simpa [reads] using nonzero, ?_⟩
        simp only [fits, write, Bool.and_eq_true, beq_iff_eq, size_lebBytes, bne_iff_ne, ne_eq]
        exact ⟨trivial, nonzero, leb_fits decoded⟩
  | foldNonce level width =>
      simp only [Wire.read, Option.bind_eq_some_iff] at read
      obtain ⟨⟨value, size, flag⟩, decoded, found⟩ := read
      split at found
      · rename_i below
        simp only [Option.some.injEq] at found
        subst found
        refine ⟨rfl, rfl, ?_⟩
        simp only [fits, write, Bool.and_eq_true, beq_iff_eq, size_lebBytes, decide_eq_true_eq]
        exact ⟨trivial, leb_fits decoded, below⟩
      · cases found
  | _ => simp [Wire.read] at read

theorem read_none {p : ByteArray} {at_ : ℕ} {op : Op} (read : Wire.read p at_ op = some none) :
    reads op = false := by
  cases op with
  | fields key count => simp [Wire.read] at read
  | exts key count => simp [Wire.read] at read
  | integer key =>
      simp only [Wire.read] at read
      split at read <;> simp at read
  | digest key =>
      simp only [Wire.read] at read
      split at read <;> simp at read
  | bounded key most =>
      simp only [Wire.read] at read
      split at read
      · simp at read
      · split at read <;> simp at read
  | work site level bits =>
      simp only [Wire.read] at read
      split at read
      · rename_i zero
        simp [reads, zero]
      · simp at read
  | foldNonce level width =>
      simp only [Wire.read, Option.bind_eq_some_iff] at read
      obtain ⟨_, _, found⟩ := read
      split at found <;> simp at found
  | _ => rfl

theorem bind_ok {α β : Type} {x : Except Malformed α} {g : α → Except Malformed β} {b : β}
    (h : (x >>= g) = .ok b) : ∃ a, x = .ok a ∧ g a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-- The fold of `decode` gives messages that fit the operations. -/
theorem fold_fits (proof : ByteArray)
    (f : Array Message × ℕ → Op × ℕ → Except Malformed (Array Message × ℕ))
    (step : ∀ acc at_ op k, f (acc, at_) (op, k) = match Wire.read proof at_ op with
      | none => .error ⟨k, at_⟩
      | some none => .ok (acc, at_)
      | some (some m) => .ok (acc.push m, at_ + m.size)) :
    ∀ (ops : List Op) (k at_ : ℕ) (acc ms : Array Message) (cursor : ℕ),
      (ops.zipIdx k).foldlM f (acc, at_) = .ok (ms, cursor) →
      ∃ new : List Message, ms = acc ++ new.toArray ∧ fitsFrom ops at_ new = true
  | [], k, at_, acc, ms, cursor, h => by
      simp only [List.zipIdx_nil, List.foldlM_nil] at h
      cases h
      exact ⟨[], by simp, rfl⟩
  | op :: ops, k, at_, acc, ms, cursor, h => by
      rw [List.zipIdx_cons, List.foldlM_cons, step] at h
      cases read : Wire.read proof at_ op with
      | none =>
          rw [read] at h
          cases h
      | some r =>
          cases r with
          | none =>
              rw [read] at h
              obtain ⟨new, rfl, fit⟩ := fold_fits proof f step ops (k + 1) at_ acc ms cursor h
              refine ⟨new, rfl, ?_⟩
              simp [fitsFrom, read_none read, fit]
          | some m =>
              rw [read] at h
              obtain ⟨new, rfl, fit⟩ :=
                fold_fits proof f step ops (k + 1) (at_ + m.size) (acc.push m) ms cursor h
              obtain ⟨offset, reading, fitm⟩ := read_fits read
              refine ⟨m :: new, by simp, ?_⟩
              simp [fitsFrom, reading, offset, fitm, fit]

/-- A closed instance of `Encode.Fit`: one `E_resp` of value zero. -/
theorem fit_integer (key : Key) : Fit #[.integer key] #[⟨0, 16, .integer 0⟩] := by
  simp [Fit, fitsFrom, fits, write, reads, size_leBytes]

end Encode

/-- The messages that `decode` gives on a proof fit the script. -/
theorem fit_of_decode {ops : Array Op} {proof : ByteArray} {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) : Encode.Fit ops messages := by
  unfold decode at decoded
  rw [← Array.foldlM_toList, Array.toList_zipIdx] at decoded
  obtain ⟨⟨ms, cursor⟩, fold, back⟩ := Encode.bind_ok decoded
  cases back
  obtain ⟨new, same, fit⟩ :=
    Encode.fold_fits proof _ (by intros; rfl) ops.toList 0 0 #[] messages cursor fold
  unfold Encode.Fit
  rw [same]
  simpa using fit

namespace Golomb

/-- The zero response fits each parameter set whose byte budget takes `count·(rice + 1)` bits. -/
theorem fits_zero (P : Params) (budget : (P.count * (P.rice + 1) + 7) / 8 ≤ P.maxBytes) :
    Fits P (Array.replicate P.count 0) = true := by
  have value : valueFits P 0 = true := valueFits_of_small (by simp) (by simp)
  have size : (encode P (Array.replicate P.count 0)).size = (P.count * (P.rice + 1) + 7) / 8 := by
    rw [size_encode]
    simp [zigzag, List.sum_replicate, Nat.add_comm]
  simp only [Fits, Bool.and_eq_true, beq_iff_eq, Array.all_eq_true, decide_eq_true_eq]
  refine ⟨⟨Array.size_replicate, fun i lt => ?_⟩, by rw [size]; exact budget⟩
  simpa using value

/-- A closed instance of `Golomb.Fits`: four zero values with two remainder bits in two bytes. -/
theorem fits_zero_closed : Fits ⟨4, 2, none, 2⟩ (Array.replicate 4 0) = true :=
  fits_zero ⟨4, 2, none, 2⟩ (by decide)

end Golomb

end NightstreamFPrime.Spec.Compression.Akita.Replay
