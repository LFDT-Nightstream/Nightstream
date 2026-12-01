import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeFit

/-! The byte form of an Akita opening proof of the pinned code (Akita revision `d50f700`) is a
function of its decoded messages: `encodeProof` of the messages that `decode` gives is the proof up
to its trailing bytes.

- `Encode.read_bytes`: the bytes that `Wire.read` reads for a message are `Encode.write` of the
  message: `leBytes_number` (the little-endian bytes of `Wire.number`), `fields_bytes`,
  `exts_bytes`, and `leb_bytes` (`lebBytes` of the nonce of `Wire.leb`, canonical or not).
- `encode_of_decode`: when `decode ops p = .ok (ms, rest)`, `encodeProof ops ms` is the bytes of `p`
  before its last `rest` bytes; `encode_of_decode_zero`: with no byte left it is `p`. With
  `decode_encode` and `fit_of_decode`, `decode` and `encodeProof` are inverse on the proofs that
  decode with no byte left and on the message lists of `Encode.Fit`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Encode

section Number

theorem foldr_lt256 (g : ℕ → ℕ) (bound : ∀ i, g i < 256) : ∀ k,
    (List.range k).foldr (fun i acc => acc * 256 + g i) 0 < 256 ^ k
  | 0 => by simp
  | k + 1 => by
      simp only [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil]
      rw [foldr_base, List.length_range, Nat.zero_mul, Nat.zero_add, pow_succ]
      have below := foldr_lt256 g bound k
      have room : g k * 256 ^ k + 256 ^ k ≤ 256 * 256 ^ k := by
        rw [← Nat.succ_mul]
        exact Nat.mul_le_mul_right _ (bound k)
      omega

theorem foldr_digit (g : ℕ → ℕ) (bound : ∀ i, g i < 256) : ∀ k j, j < k →
    (List.range k).foldr (fun i acc => acc * 256 + g i) 0 / 256 ^ j % 256 = g j
  | 0, _, lt => absurd lt (Nat.not_lt_zero _)
  | k + 1, j, lt => by
      simp only [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil]
      rw [foldr_base, List.length_range, Nat.zero_mul, Nat.zero_add]
      have small := foldr_lt256 g bound k
      by_cases same : j = k
      · subst same
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt small,
          Nat.zero_add, Nat.mod_eq_of_lt (bound j)]
      · have power : 256 ^ k = 256 ^ (k - j - 1) * 256 * 256 ^ j := by
          rw [← pow_succ, ← pow_add]
          congr 1
          omega
        rw [power, ← Nat.mul_assoc, ← Nat.mul_assoc, Nat.add_comm,
          Nat.add_mul_div_right _ _ (by positivity), Nat.add_mul_mod_self_right,
          foldr_digit g bound k j (by omega)]

theorem get_eq {p : ByteArray} {i : ℕ} (inside : i < p.size) : p.get! i = p[i] := by
  show p.data[i]! = p.data[i]
  exact getElem!_pos p.data i inside

/-- The `k` bytes from `at_` are the little-endian bytes of `Wire.number`. -/
theorem leBytes_number {p : ByteArray} {at_ k : ℕ} (room : at_ + k ≤ p.size) :
    leBytes k (Wire.number p at_ k) = p.extract at_ (at_ + k) := by
  apply ByteArray.ext_getElem (by rw [size_leBytes, ByteArray.size_extract]; omega)
  intro i inside _
  rw [size_leBytes] at inside
  have digit := foldr_digit (fun i => (p.get! (at_ + i)).toNat) (fun i => UInt8.toNat_lt _) k i
    inside
  have power : (2 : ℕ) ^ (8 * i) = 256 ^ i := by rw [pow_mul]; norm_num
  rw [ByteArray.getElem_extract,
    ← get_eq (p := leBytes k (Wire.number p at_ k)) (by rw [size_leBytes]; exact inside),
    get_leBytes inside, ← get_eq (p := p) (by omega), power]
  unfold Wire.number
  rw [digit]
  simp

theorem le64_word {p : ByteArray} {at_ : ℕ} (room : at_ + 8 ≤ p.size) :
    le64 (Wire.word p at_).toNat = p.extract at_ (at_ + 8) := by
  have same : (Wire.word p at_).toNat = Wire.number p at_ 8 :=
    (foldWord (fun i => p.get! (at_ + i)) (List.range 8) (by simp)).1
  rw [same]
  exact leBytes_number room

end Number

section Fields

theorem fieldBytes_push (acc : Array Fq) (a : Fq) :
    fieldBytes (acc.push a) = fieldBytes acc ++ le64 a.word.toNat := by
  rw [fieldBytes_eq, fieldBytes_eq, Array.toList_push]
  unfold fieldList
  rw [List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem fields_fold_bytes (p : ByteArray) (at_ : ℕ) : ∀ (n s : ℕ) (acc v : Array Fq),
    at_ + 8 * (s + n) ≤ p.size →
    (List.range' s n).foldlM (fun values i =>
      (Fq.ofWord? (Wire.word p (at_ + 8 * i))).map values.push) acc = some v →
    fieldBytes v = fieldBytes acc ++ p.extract (at_ + 8 * s) (at_ + 8 * (s + n))
  | 0, s, acc, v, _, h => by
      simp only [List.range'_zero, List.foldlM_nil, Option.pure_def, Option.some.injEq] at h
      subst h
      simp
  | n + 1, s, acc, v, room, h => by
      rw [List.range'_succ, List.foldlM_cons] at h
      cases hw : Fq.ofWord? (Wire.word p (at_ + 8 * s)) with
      | none => simp [hw] at h
      | some a =>
          simp only [hw, Option.map_some, Option.bind_eq_bind, Option.bind_some] at h
          have same : a.word = Wire.word p (at_ + 8 * s) := (Fq.ofWord?_canonical hw).1
          rw [fields_fold_bytes p at_ n (s + 1) (acc.push a) v (by omega) h, fieldBytes_push,
            same, le64_word (by omega), ByteArray.append_assoc,
            show at_ + 8 * (s + 1) = at_ + 8 * s + 8 by ring, ByteArray.extract_append_extract]
          congr 2 <;> omega

theorem fields_bytes {p : ByteArray} {at_ count : ℕ} {v : Array Fq}
    (decoded : Wire.fields p at_ count = some v) :
    at_ + 8 * count ≤ p.size ∧ fieldBytes v = p.extract at_ (at_ + 8 * count) := by
  unfold Wire.fields at decoded
  split at decoded
  · cases decoded
  · rename_i room
    refine ⟨by omega, ?_⟩
    rw [List.range_eq_range'] at decoded
    rw [fields_fold_bytes p at_ count 0 _ v (by omega) decoded]
    simp [fieldBytes]

theorem exts_bytes {p : ByteArray} {at_ count : ℕ} {w : Array Ext}
    (decoded : Wire.exts p at_ count = some w) :
    at_ + 16 * count ≤ p.size ∧ extBytes w = p.extract at_ (at_ + 16 * count) := by
  simp only [Wire.exts, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
    Option.some.injEq] at decoded
  obtain ⟨values, flatDecoded, rfl⟩ := decoded
  obtain ⟨room, bytes⟩ := fields_bytes flatDecoded
  have size := fields_size flatDecoded
  refine ⟨by omega, ?_⟩
  have lists : flat ((List.range count).map fun i =>
      (⟨values[2 * i]!, values[2 * i + 1]!⟩ : Ext)) = values.toList := by
    apply List.ext_getElem?
    intro j
    by_cases inside : j < 2 * count
    · obtain ⟨i, rfl | rfl⟩ : ∃ i, j = 2 * i ∨ j = 2 * i + 1 := ⟨j / 2, by omega⟩
      · rw [(flat_getElem _ i (by simp; omega)).1, Array.getElem?_toList,
          Array.getElem?_eq_getElem (by omega)]
        simp [getElem!_pos values (2 * i) (by omega)]
      · rw [(flat_getElem _ i (by simp; omega)).2, Array.getElem?_toList,
          Array.getElem?_eq_getElem (by omega)]
        simp [getElem!_pos values (2 * i + 1) (by omega)]
    · rw [List.getElem?_eq_none (by rw [length_flat]; simp; omega),
        List.getElem?_eq_none (by simp; omega)]
  rw [extBytes_eq, show at_ + 16 * count = at_ + 8 * (2 * count) by ring, ← bytes]
  simp only [Array.toList_map, Array.toList_range, lists, Array.toArray_toList]

end Fields

section Leb

theorem digit_step {val c i j : ℕ} (small : val < 2 ^ (7 * i)) (le : j ≤ i) :
    (val + c * 2 ^ (7 * i)) / 2 ^ (7 * j) % 128 =
      if j = i then c % 128 else val / 2 ^ (7 * j) % 128 := by
  split
  · rename_i same
    subst same
    rw [Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt small, Nat.zero_add]
  · rename_i other
    have power : 2 ^ (7 * i) = 2 ^ (7 * (i - j - 1)) * 128 * 2 ^ (7 * j) := by
      rw [show (128 : ℕ) = 2 ^ 7 by norm_num, ← pow_add, ← pow_add]
      congr 1
      omega
    rw [power, ← Nat.mul_assoc, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ (by positivity),
      Nat.add_mul_mod_self_right]

theorem leb_go_bytes (p : ByteArray) (at_ most : ℕ) (d : ℕ) : ∀ (i val : ℕ), most - i = d →
    val < 2 ^ (7 * i) →
    (∀ j < i, (p.get! (at_ + j)).toNat = val / 2 ^ (7 * j) % 128 + 128) →
    ∀ {value size : ℕ} {flag : Bool},
      Wire.leb.go p at_ most i val = some (value, size, flag) →
      at_ + size ≤ p.size ∧ ∀ j < size, (p.get! (at_ + j)).toNat =
        value / 2 ^ (7 * j) % 128 + if j + 1 < size then 128 else 0 := by
  induction d with
  | zero =>
      intro i val gap small before value size flag h
      rw [Wire.leb.go, ite_eq_right (by omega)] at h
      cases h
  | succ d ih =>
      intro i val gap small before value size flag h
      rw [Wire.leb.go, ite_eq_left (by omega)] at h
      split at h
      · rename_i inside
        have byte := UInt8.toNat_lt (p.get! (at_ + i))
        generalize hb : (p.get! (at_ + i)).toNat = b at h byte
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
        have lower : ∀ j < i, (val + b % 128 * 2 ^ (7 * i)) / 2 ^ (7 * j) % 128 =
            val / 2 ^ (7 * j) % 128 := fun j lt => by
          rw [digit_step small (by omega), ite_eq_right (by omega)]
        have top : (val + b % 128 * 2 ^ (7 * i)) / 2 ^ (7 * i) % 128 = b % 128 := by
          rw [digit_step small le_rfl, ite_eq_left rfl, Nat.mod_mod]
        simp only at h
        split at h
        · rename_i last
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          refine ⟨by omega, fun j lt => ?_⟩
          by_cases same : j = i
          · subst same
            rw [hb, top, ite_eq_right (by omega)]
            omega
          · rw [before j (by omega), lower j (by omega), ite_eq_left (by omega)]
        · rename_i more
          refine ih (i + 1) _ (by omega) step (fun j lt => ?_) h
          by_cases same : j = i
          · subst same
            rw [hb, top]
            omega
          · rw [before j (by omega), lower j (by omega)]
      · cases h

/-- The bytes of a nonce of `Wire.leb` are `lebBytes` of its value in its length. -/
theorem leb_bytes {p : ByteArray} {at_ most value size : ℕ} {flag : Bool}
    (decoded : Wire.leb p at_ most = some (value, size, flag)) :
    at_ + size ≤ p.size ∧ lebBytes value size = p.extract at_ (at_ + size) := by
  unfold Wire.leb at decoded
  obtain ⟨room, bytes⟩ := leb_go_bytes p at_ most (most - 0) 0 0 rfl (by norm_num)
    (fun j lt => absurd lt (Nat.not_lt_zero _)) decoded
  refine ⟨room, ByteArray.ext_getElem (by rw [size_lebBytes, ByteArray.size_extract]; omega) ?_⟩
  intro j inside _
  rw [size_lebBytes] at inside
  rw [ByteArray.getElem_extract,
    ← get_eq (p := lebBytes value size) (by rw [size_lebBytes]; exact inside), get_lebBytes inside,
    ← get_eq (p := p) (by omega)]
  apply UInt8.toNat_inj.mp
  rw [toNat_lebByte, bytes j inside]

end Leb

section Read

theorem extract_append_end (p : ByteArray) {a b c : ℕ} (ab : a ≤ b) (bc : b ≤ c) :
    p.extract a b ++ p.extract b c = p.extract a c := by
  rw [ByteArray.extract_append_extract, Nat.min_eq_left ab, Nat.max_eq_right bc]

/-- The bytes that `Wire.read` reads for a message are `write` of the message. -/
theorem read_bytes {p : ByteArray} {at_ : ℕ} {op : Op} {m : Message}
    (read : Wire.read p at_ op = some (some m)) :
    at_ + m.size ≤ p.size ∧ p.extract at_ (at_ + m.size) = write op m := by
  cases op with
  | fields key count =>
      simp only [Wire.read, Option.map_eq_some_iff, Option.some.injEq] at read
      obtain ⟨v, decoded, rfl⟩ := read
      obtain ⟨room, bytes⟩ := fields_bytes decoded
      exact ⟨room, bytes.symm⟩
  | exts key count =>
      simp only [Wire.read, Option.map_eq_some_iff, Option.some.injEq] at read
      obtain ⟨w, decoded, rfl⟩ := read
      obtain ⟨room, bytes⟩ := exts_bytes decoded
      exact ⟨room, bytes.symm⟩
  | integer key =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · rename_i room
        simp only [Option.some.injEq] at read
        subst read
        dsimp only
        exact ⟨by omega, (leBytes_number (by omega)).symm⟩
  | digest key =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · rename_i room
        simp only [Option.some.injEq] at read
        subst read
        dsimp only
        exact ⟨by omega, rfl⟩
  | bounded key most =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · split at read
        · cases read
        · rename_i room bounds
          simp only [Option.some.injEq] at read
          subst read
          dsimp only
          refine ⟨by omega, ?_⟩
          simp only [write]
          rw [ByteArray.size_extract, show min (at_ + 4 + Wire.number p at_ 4) p.size - (at_ + 4) =
            Wire.number p at_ 4 by omega, leBytes_number (by omega),
            extract_append_end p (by omega) (by omega), Nat.add_assoc]
  | work site level bits =>
      simp only [Wire.read] at read
      split at read
      · cases read
      · simp only [Option.map_eq_some_iff, Option.some.injEq] at read
        obtain ⟨⟨value, size, flag⟩, decoded, rfl⟩ := read
        obtain ⟨room, bytes⟩ := leb_bytes decoded
        exact ⟨room, bytes.symm⟩
  | foldNonce level width =>
      simp only [Wire.read, Option.bind_eq_some_iff] at read
      obtain ⟨⟨value, size, flag⟩, decoded, found⟩ := read
      split at found
      · simp only [Option.some.injEq] at found
        subst found
        obtain ⟨room, bytes⟩ := leb_bytes decoded
        exact ⟨room, bytes.symm⟩
      · cases found
  | _ => simp [Wire.read] at read

/-- The fold of `decode` reads the bytes of `encodeFrom` of its messages. -/
theorem fold_bytes (proof : ByteArray)
    (f : Array Message × ℕ → Op × ℕ → Except Malformed (Array Message × ℕ))
    (step : ∀ acc at_ op k, f (acc, at_) (op, k) = match Wire.read proof at_ op with
      | none => .error ⟨k, at_⟩
      | some none => .ok (acc, at_)
      | some (some m) => .ok (acc.push m, at_ + m.size)) :
    ∀ (ops : List Op) (k at_ : ℕ) (acc ms : Array Message) (cursor : ℕ), at_ ≤ proof.size →
      (ops.zipIdx k).foldlM f (acc, at_) = .ok (ms, cursor) →
      ∃ new : List Message, ms = acc ++ new.toArray ∧ at_ ≤ cursor ∧ cursor ≤ proof.size ∧
        proof.extract at_ cursor = encodeFrom ByteArray.empty ops new
  | [], k, at_, acc, ms, cursor, inside, h => by
      simp only [List.zipIdx_nil, List.foldlM_nil] at h
      cases h
      exact ⟨[], by simp, le_rfl, inside, by simp [encodeFrom]⟩
  | op :: ops, k, at_, acc, ms, cursor, inside, h => by
      rw [List.zipIdx_cons, List.foldlM_cons, step] at h
      cases read : Wire.read proof at_ op with
      | none =>
          rw [read] at h
          cases h
      | some r =>
          cases r with
          | none =>
              rw [read] at h
              obtain ⟨new, rfl, le, room, bytes⟩ :=
                fold_bytes proof f step ops (k + 1) at_ acc ms cursor inside h
              refine ⟨new, rfl, le, room, ?_⟩
              rw [encodeFrom_silent (read_none read), bytes]
          | some m =>
              rw [read] at h
              obtain ⟨room, bytes⟩ := read_bytes read
              obtain ⟨new, rfl, le, end_, rest⟩ :=
                fold_bytes proof f step ops (k + 1) (at_ + m.size) (acc.push m) ms cursor room h
              have reading := (read_fits read).2.1
              refine ⟨m :: new, by simp, by omega, end_, ?_⟩
              rw [encodeFrom_reads reading, ← bytes, ← rest,
                extract_append_end proof (by omega) le]

end Read

end Encode

/-- `encodeProof` of the messages that `decode` gives is the bytes of the proof before its last
`rest` bytes. -/
theorem encode_of_decode {ops : Array Op} {proof : ByteArray} {messages : Array Message}
    {rest : ℕ} (decoded : decode ops proof = .ok (messages, rest)) :
    encodeProof ops messages = proof.extract 0 (proof.size - rest) := by
  unfold decode at decoded
  rw [← Array.foldlM_toList, Array.toList_zipIdx] at decoded
  obtain ⟨⟨ms, cursor⟩, fold, back⟩ := Encode.bind_ok decoded
  cases back
  obtain ⟨new, same, -, room, bytes⟩ :=
    Encode.fold_bytes proof _ (by intros; rfl) ops.toList 0 0 #[] messages cursor
      (Nat.zero_le _) fold
  have list : messages.toList = new := by rw [same]; simp
  rw [encodeProof, list, ← bytes, show proof.size - (proof.size - cursor) = cursor by omega]

/-- With no byte left, `encodeProof` of the messages that `decode` gives is the proof. -/
theorem encode_of_decode_zero {ops : Array Op} {proof : ByteArray} {messages : Array Message}
    (decoded : decode ops proof = .ok (messages, 0)) : encodeProof ops messages = proof := by
  rw [encode_of_decode decoded, Nat.sub_zero, ByteArray.extract_zero_size]

end NightstreamFPrime.Spec.Compression.Akita.Replay
