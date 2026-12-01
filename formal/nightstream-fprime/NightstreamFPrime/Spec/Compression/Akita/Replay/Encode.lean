import NightstreamFPrime.Spec.Compression.Akita.Replay.Readback

/-! The byte writers of the messages of an Akita opening proof of the pinned code (Akita revision
`d50f700`, `crates/akita-transcript/src/proof_stream.rs`, `proof_stream/nonce.rs`): one writer for
each reader of `Wire.read`, and its round trip.

- `fieldBytes` writes each element as 8 little-endian bytes (`FieldAtom`), `extBytes` writes
  `c0` then `c1` (`ExtensionAtom`), `leBytes k n` writes `n` as `k` little-endian bytes (the `u128`
  of `E_resp`, the `u32` length of `receive_bounded_bytes`), and `lebBytes value size` writes
  `value` as LEB128 in `size` bytes (`NonceAtom::wire` for the shortest size).
- `Encode.write op m` is the bytes of the message `m` of the operation `op`. `Encode.fits op m`
  holds when `Wire.read` gives `m` back from these bytes (`Encode.read_write`). An operation with
  `Encode.reads op = false` reads nothing (`Encode.read_silent`).
- The round trip of each reader: `number_leBytes`, `fields_fieldBytes`, `exts_extBytes`,
  `leb_lebBytes`, `extract_mid`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

/-- `n` as `k` little-endian bytes. -/
def leBytes (k n : ℕ) : ByteArray :=
  ByteArray.mk ((Array.range k).map fun i => (n / 2 ^ (8 * i) % 256).toUInt8)

/-- The elements as 8-byte little-endian words. -/
def fieldBytes (values : Array Fq) : ByteArray :=
  values.foldl (fun out a => out ++ le64 a.word.toNat) ByteArray.empty

/-- Byte `i` of `value` as LEB128 in `size` bytes. -/
def lebByte (value size i : ℕ) : UInt8 :=
  (value / 2 ^ (7 * i) % 128 + if i + 1 < size then 128 else 0).toUInt8

/-- `value` as LEB128 in `size` bytes: seven bits in each byte, the high bit on each byte but the
last. -/
def lebBytes (value size : ℕ) : ByteArray :=
  ByteArray.mk ((Array.range size).map (lebByte value size))

/-- The flag `canonical` of `Wire.leb` on `lebBytes value size`: one byte, or a last byte that is
not zero. -/
def lebCanonical (value size : ℕ) : Bool :=
  size == 1 || value / 2 ^ (7 * (size - 1)) % 128 != 0

namespace Encode

/-- The operation reads a message from the proof. -/
def reads : Op → Bool
  | .fields .. | .exts .. | .integer _ | .digest _ | .bounded .. | .foldNonce .. => true
  | .work _ _ bits => bits != 0
  | _ => false

def canonical (a : Fq) : Bool := decide (a.word.toNat < fieldModulus)

/-- The bytes of the message `m` of the operation `op`. -/
def write (op : Op) (m : Message) : ByteArray :=
  match op, m.data with
  | .fields .., .fields v => fieldBytes v
  | .exts .., .exts v => extBytes v
  | .integer _, .integer v => leBytes 16 v
  | .digest _, .bytes v => v
  | .bounded .., .bytes v => leBytes 4 v.size ++ v
  | .work .., .nonce v _ => lebBytes v m.size
  | .foldNonce .., .nonce v _ => lebBytes v m.size
  | _, _ => ByteArray.empty

/-- A nonce `value` of `size` bytes, at most `most`, with the flag of its last byte. -/
def nonceFits (most value size : ℕ) (flag : Bool) : Bool :=
  decide (0 < size) && decide (size ≤ most) && decide (value < 2 ^ (7 * size)) &&
    flag == lebCanonical value size

/-- `Wire.read` gives `m` back from `write op m`: the size of the bytes, the data of the
operation, its count, canonical words, `E_resp` below `2^128`, a digest of 32 bytes, a payload of
at most `max` bytes, a nonce of at most `⌈(bits + 7)/7⌉` or 5 bytes with its flag, and a response
nonce below `2^32`. -/
def fits (op : Op) (m : Message) : Bool :=
  m.size == (write op m).size && match op, m.data with
  | .fields _ count, .fields v => v.size == count && v.all canonical
  | .exts _ count, .exts v => v.size == count && v.all fun e => canonical e.c0 && canonical e.c1
  | .integer _, .integer v => decide (v < 2 ^ 128)
  | .digest _, .bytes v => v.size == 32
  | .bounded _ most, .bytes v => decide (v.size ≤ most) && decide (v.size < 2 ^ 32)
  | .work _ _ bits, .nonce v flag => bits != 0 && nonceFits ((bits + 13) / 7) v m.size flag
  | .foldNonce .., .nonce v flag => nonceFits 5 v m.size flag && decide (v < 2 ^ 32)
  | _, _ => false

section Bytes

theorem get_mid (A B C : ByteArray) {i : ℕ} (inside : i < B.size) :
    (A ++ B ++ C).get! (A.size + i) = B.get! i := by
  show (A ++ B ++ C).data[A.size + i]! = B.data[i]!
  have hA : A.data.size = A.size := rfl
  have hB : B.data.size = B.size := rfl
  rw [ByteArray.data_append, ByteArray.data_append, getElem!_pos B.data i (by omega),
    getElem!_pos _ _ (by simp only [Array.size_append]; omega),
    Array.getElem_append_left (by simp only [Array.size_append]; omega),
    Array.getElem_append_right (by omega)]
  simp only [hA, Nat.add_sub_cancel_left]

theorem extract_mid (A B C : ByteArray) : (A ++ B ++ C).extract A.size (A.size + B.size) = B := by
  have shifted := ByteArray.extract_append_size_add (a := A) (b := B ++ C) (i := 0) (j := B.size)
  rw [Nat.add_zero] at shifted
  rw [ByteArray.append_assoc, shifted, ByteArray.extract_append_eq_left rfl]

theorem size_leBytes (k n : ℕ) : (leBytes k n).size = k := by
  show ((Array.range k).map _).size = k
  simp

theorem get_leBytes {k n i : ℕ} (inside : i < k) :
    (leBytes k n).get! i = (n / 2 ^ (8 * i) % 256).toUInt8 := by
  show ((Array.range k).map _)[i]! = _
  rw [getElem!_pos _ _ (by simpa using inside)]
  simp

theorem size_lebBytes (value size : ℕ) : (lebBytes value size).size = size := by
  show ((Array.range size).map _).size = size
  simp

theorem get_lebBytes {value size i : ℕ} (inside : i < size) :
    (lebBytes value size).get! i = lebByte value size i := by
  show ((Array.range size).map _)[i]! = _
  rw [getElem!_pos _ _ (by simpa using inside)]
  simp

theorem toNat_lebByte (value size i : ℕ) :
    (lebByte value size i).toNat = value / 2 ^ (7 * i) % 128 + if i + 1 < size then 128 else 0 := by
  unfold lebByte
  generalize value / 2 ^ (7 * i) = x
  have below : x % 128 < 128 := Nat.mod_lt _ (by norm_num)
  by_cases h : i + 1 < size <;>
    simp only [h, ↓reduceIte, Nat.toUInt8_eq, UInt8.toNat_ofNat', Nat.reducePow] <;> omega

end Bytes

section Number

theorem foldr_base (g : ℕ → ℕ) (init : ℕ) : ∀ l : List ℕ,
    l.foldr (fun i acc => acc * 256 + g i) init =
      init * 256 ^ l.length + l.foldr (fun i acc => acc * 256 + g i) 0
  | [] => by simp
  | a :: l => by
      simp only [List.foldr_cons, List.length_cons, foldr_base g init l, pow_succ]
      ring

theorem foldr_digits (g : ℕ → ℕ) (N : ℕ) : ∀ k, (∀ i < k, g i = N / 256 ^ i % 256) →
    (List.range k).foldr (fun i acc => acc * 256 + g i) 0 = N % 256 ^ k
  | 0, _ => by simp [Nat.mod_one]
  | k + 1, digits => by
      simp only [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil]
      rw [foldr_base, List.length_range, foldr_digits g N k (fun i lt => digits i (by omega)),
        digits k (by omega), Nat.mod_pow_succ]
      ring

/-- `Wire.number` reads `n` back from its `k` little-endian bytes. -/
theorem number_leBytes (A C : ByteArray) {k n : ℕ} (small : n < 2 ^ (8 * k)) :
    Wire.number (A ++ leBytes k n ++ C) A.size k = n := by
  have digits : ∀ i < k,
      ((A ++ leBytes k n ++ C).get! (A.size + i)).toNat = n / 256 ^ i % 256 := by
    intro i lt
    have power : (2 : ℕ) ^ (8 * i) = 256 ^ i := by rw [pow_mul]; norm_num
    rw [get_mid A _ C (by rw [size_leBytes]; exact lt), get_leBytes lt, power]
    simp [Nat.toUInt8_eq, UInt8.toNat_ofNat']
  have small' : n < 256 ^ k := by
    have power : (2 : ℕ) ^ (8 * k) = 256 ^ k := by rw [pow_mul]; norm_num
    rw [← power]
    exact small
  unfold Wire.number
  rw [foldr_digits _ n k digits, Nat.mod_eq_of_lt small']

end Number

section Fields

/-- `fieldBytes` of the elements of a list. -/
def fieldList (l : List Fq) : ByteArray :=
  l.foldl (fun out a => out ++ le64 a.word.toNat) ByteArray.empty

theorem foldl_field (init : ByteArray) : ∀ l : List Fq,
    l.foldl (fun out a => out ++ le64 a.word.toNat) init = init ++ fieldList l
  | [] => by simp [fieldList]
  | a :: l => by
      unfold fieldList
      simp only [List.foldl_cons]
      rw [foldl_field (init ++ _) l, foldl_field (ByteArray.empty ++ _) l]
      simp [ByteArray.append_assoc]

theorem fieldList_cons (a : Fq) (l : List Fq) :
    fieldList (a :: l) = le64 a.word.toNat ++ fieldList l := by
  rw [fieldList, List.foldl_cons, foldl_field, ByteArray.empty_append]

theorem fieldBytes_eq (v : Array Fq) : fieldBytes v = fieldList v.toList := by
  rw [fieldBytes, ← Array.foldl_toList]
  rfl

theorem size_fieldList : ∀ l : List Fq, (fieldList l).size = 8 * l.length
  | [] => by simp [fieldList]
  | a :: l => by
      rw [fieldList_cons, ByteArray.size_append, size_fieldList l, List.length_cons]
      have : (le64 a.word.toNat).size = 8 := size_leBytes 8 _
      omega

theorem size_fieldBytes (v : Array Fq) : (fieldBytes v).size = 8 * v.size := by
  rw [fieldBytes_eq, size_fieldList, Array.length_toList]

theorem fields_fold (p : ByteArray) (at_ : ℕ) : ∀ (l : List Fq) (s : ℕ)
    (front rest : Array UInt8) (acc : Array Fq), front.size = at_ + 8 * s →
    (∀ a ∈ l, a.word.toNat < fieldModulus) →
    p.data = front ++ (fieldList l).data ++ rest →
    (List.range' s l.length).foldlM (fun values i =>
      (Fq.ofWord? (Wire.word p (at_ + 8 * i))).map values.push) acc = some (acc ++ l.toArray)
  | [], _, _, _, acc, _, _, _ => by simp
  | a :: l, s, front, rest, acc, sized, below, split => by
      have word : Wire.word p (at_ + 8 * s) = a.word := by
        have read := word_of_data (bytes := p) (front := front)
          (rest := (fieldList l).data ++ rest) a.word.toNat_lt
          (by simp only [split, fieldList_cons, ByteArray.data_append, Array.append_assoc])
        rw [sized] at read
        rw [read]
        simp only [Nat.toUInt64, UInt64.ofNat_toNat]
      have ok : Fq.ofWord? a.word = some a := by
        simp [Fq.ofWord?, below a (by simp)]
      rw [List.length_cons, List.range'_succ, List.foldlM_cons, word, ok]
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some]
      have size8 : (le64 a.word.toNat).data.size = 8 := size_leBytes 8 _
      rw [fields_fold p at_ l (s + 1) (front ++ (le64 a.word.toNat).data) rest (acc.push a)
        (by rw [Array.size_append, size8, sized]; ring)
        (fun b member => below b (List.mem_cons_of_mem a member))
        (by simp only [split, fieldList_cons, ByteArray.data_append, Array.append_assoc])]
      simp

/-- `Wire.fields` reads the canonical words back from their bytes. -/
theorem fields_fieldBytes (A C : ByteArray) {v : Array Fq}
    (below : ∀ a ∈ v, a.word.toNat < fieldModulus) :
    Wire.fields (A ++ fieldBytes v ++ C) A.size v.size = some v := by
  unfold Wire.fields
  rw [ite_eq_right (by simp only [ByteArray.size_append, size_fieldBytes]; omega),
    List.range_eq_range', Array.emptyWithCapacity_eq, ← Array.length_toList]
  have read := fields_fold (A ++ fieldBytes v ++ C) A.size v.toList 0 A.data C.data #[]
    (by rw [Nat.mul_zero, Nat.add_zero]; rfl) (fun a member => below a (by simpa using member))
    (by rw [ByteArray.data_append, ByteArray.data_append, fieldBytes_eq])
  rw [read]
  simp

end Fields

section Exts

/-- The coordinates of the elements in order. -/
def flat (l : List Ext) : List Fq := l.flatMap fun e => [e.c0, e.c1]

theorem flat_cons (e : Ext) (l : List Ext) : flat (e :: l) = e.c0 :: e.c1 :: flat l := by
  simp [flat]

theorem foldl_ext (init : ByteArray) : ∀ l : List Ext,
    l.foldl (fun out e => out ++ le64 e.c0.word.toNat ++ le64 e.c1.word.toNat) init =
      init ++ fieldList (flat l)
  | [] => by simp [flat, fieldList]
  | e :: l => by
      rw [List.foldl_cons, foldl_ext _ l, flat_cons, fieldList_cons, fieldList_cons]
      simp only [ByteArray.append_assoc]

theorem extBytes_eq (v : Array Ext) : extBytes v = fieldBytes (flat v.toList).toArray := by
  rw [extBytes, ← Array.foldl_toList, foldl_ext, ByteArray.empty_append, fieldBytes_eq,
    List.toList_toArray]

theorem length_flat : ∀ l : List Ext, (flat l).length = 2 * l.length
  | [] => rfl
  | e :: l => by
      rw [flat_cons, List.length_cons, List.length_cons, length_flat l, List.length_cons]
      ring

theorem flat_getElem : ∀ (l : List Ext) (i : ℕ) (inside : i < l.length),
    (flat l)[2 * i]? = some l[i].c0 ∧ (flat l)[2 * i + 1]? = some l[i].c1
  | [], _, inside => absurd inside (by simp)
  | e :: l, 0, _ => by simp [flat_cons]
  | e :: l, i + 1, inside => by
      have step := flat_getElem l i (by simpa using inside)
      rw [flat_cons, show 2 * (i + 1) = 2 * i + 1 + 1 by ring,
        show 2 * i + 1 + 1 + 1 = 2 * i + 1 + 1 + 1 by rfl]
      simpa using step

theorem size_extBytes (v : Array Ext) : (extBytes v).size = 16 * v.size := by
  rw [extBytes_eq, size_fieldBytes, List.size_toArray, length_flat, Array.length_toList]
  ring

/-- `Wire.exts` reads the canonical elements back from their bytes. -/
theorem exts_extBytes (A C : ByteArray) {v : Array Ext}
    (below : ∀ e ∈ v, e.c0.word.toNat < fieldModulus ∧ e.c1.word.toNat < fieldModulus) :
    Wire.exts (A ++ extBytes v ++ C) A.size v.size = some v := by
  have canonicalFlat : ∀ a ∈ (flat v.toList).toArray, a.word.toNat < fieldModulus := by
    intro a member
    simp only [List.mem_toArray, flat, List.mem_flatMap] at member
    obtain ⟨e, inV, same⟩ := member
    simp only [List.mem_cons, List.not_mem_nil, or_false] at same
    rcases same with rfl | rfl
    · exact (below e (by simpa using inV)).1
    · exact (below e (by simpa using inV)).2
  have read := fields_fieldBytes A C canonicalFlat
  rw [List.size_toArray, length_flat, Array.length_toList, ← extBytes_eq] at read
  unfold Wire.exts
  rw [read]
  simp only [Option.pure_def, Option.bind_eq_bind, Option.bind_some, Option.some.injEq]
  apply Array.ext (by simp)
  intro i inside _
  simp only [Array.size_map, Array.size_range] at inside
  obtain ⟨c0, c1⟩ := flat_getElem v.toList i (by simpa using inside)
  simp only [Array.getElem_map, Array.getElem_range, getElem!_def, List.getElem?_toArray, c0, c1,
    Array.getElem_toList]

end Exts

section Leb

theorem mod_step (value i : ℕ) :
    value % 2 ^ (7 * i) + value / 2 ^ (7 * i) % 128 * 2 ^ (7 * i) =
      value % 2 ^ (7 * (i + 1)) := by
  rw [show 7 * (i + 1) = 7 * i + 7 by ring, pow_add, Nat.mod_mul,
    show (2 : ℕ) ^ 7 = 128 by norm_num]
  ring

theorem leb_go (p : ByteArray) (at_ most value size : ℕ) (inside : size ≤ most)
    (room : at_ + size ≤ p.size) (bytes : ∀ i < size, p.get! (at_ + i) = lebByte value size i)
    (small : value < 2 ^ (7 * size)) : ∀ d i, i + d + 1 = size →
      Wire.leb.go p at_ most i (value % 2 ^ (7 * i)) = some (value, size, lebCanonical value size)
  | 0, i, last => by
      obtain rfl : size = i + 1 := by omega
      have h : ¬ i + 1 < i + 1 := Nat.lt_irrefl _
      have below : value / 2 ^ (7 * i) % 128 < 128 := Nat.mod_lt _ (by norm_num)
      rw [Wire.leb.go, ite_eq_left (by omega), ite_eq_left (by omega)]
      simp only [bytes i (by omega), toNat_lebByte, h, ↓reduceIte, Nat.add_zero, below,
        Nat.mod_mod]
      rw [mod_step, Nat.mod_eq_of_lt small]
      cases i <;> simp [lebCanonical]
  | d + 1, i, more => by
      have h : i + 1 < size := by omega
      have big : ¬ value / 2 ^ (7 * i) % 128 + 128 < 128 := by omega
      rw [Wire.leb.go, ite_eq_left (by omega), ite_eq_left (by omega)]
      simp only [bytes i (by omega), toNat_lebByte, h, ↓reduceIte, big, Nat.add_mod_right,
        Nat.mod_mod]
      rw [mod_step]
      exact leb_go p at_ most value size inside room bytes small d (i + 1) (by omega)

/-- `Wire.leb` reads `value`, its length and its flag back from its LEB128 bytes. -/
theorem leb_lebBytes (A C : ByteArray) {value size most : ℕ} (pos : 0 < size)
    (inside : size ≤ most) (small : value < 2 ^ (7 * size)) :
    Wire.leb (A ++ lebBytes value size ++ C) A.size most =
      some (value, size, lebCanonical value size) := by
  unfold Wire.leb
  have read := leb_go (A ++ lebBytes value size ++ C) A.size most value size inside
    (by simp only [ByteArray.size_append, size_lebBytes]; omega)
    (fun i lt => by rw [get_mid A _ C (by rw [size_lebBytes]; exact lt), get_lebBytes lt]) small
    (size - 1) 0 (by omega)
  rw [Nat.mul_zero, pow_zero, Nat.mod_one] at read
  exact read

end Leb

section Read

theorem read_silent (p : ByteArray) (at_ : ℕ) {op : Op} (silent : reads op = false) :
    Wire.read p at_ op = some none := by
  cases op <;> simp_all [reads, Wire.read]

theorem read_fields (A C : ByteArray) {key : Key} {count : ℕ} {m : Message}
    (fit : fits (.fields key count) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.fields key count) m ++ C) A.size (.fields key count) =
      some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp only [fits, write, beq_iff_eq, Bool.and_eq_true, Array.all_eq_true, canonical,
      decide_eq_true_eq] at fit
    obtain ⟨sized, rfl, below⟩ := fit
    simp only [write, Wire.read]
    rw [fields_fieldBytes A C fun a member => by
      obtain ⟨i, lt, rfl⟩ := Array.mem_iff_getElem.mp member
      exact below i lt]
    rw [sized, size_fieldBytes]
    rfl
  all_goals simp [fits] at fit

theorem read_exts (A C : ByteArray) {key : Key} {count : ℕ} {m : Message}
    (fit : fits (.exts key count) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.exts key count) m ++ C) A.size (.exts key count) = some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp [fits] at fit
  · simp only [fits, write, beq_iff_eq, Bool.and_eq_true, Array.all_eq_true, canonical,
      decide_eq_true_eq] at fit
    obtain ⟨sized, rfl, below⟩ := fit
    simp only [write, Wire.read]
    rw [exts_extBytes A C fun e member => by
      obtain ⟨i, lt, rfl⟩ := Array.mem_iff_getElem.mp member
      exact below i lt]
    rw [sized, size_extBytes]
    rfl
  all_goals simp [fits] at fit

theorem read_integer (A C : ByteArray) {key : Key} {m : Message}
    (fit : fits (.integer key) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.integer key) m ++ C) A.size (.integer key) = some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp [fits] at fit
  · simp [fits] at fit
  · simp only [fits, write, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq, size_leBytes] at fit
    obtain ⟨rfl, small⟩ := fit
    simp only [write, Wire.read, ByteArray.size_append, size_leBytes]
    rw [ite_eq_right (by omega), number_leBytes A C (by simpa using small)]
  all_goals simp [fits] at fit

theorem read_digest (A C : ByteArray) {key : Key} {m : Message}
    (fit : fits (.digest key) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.digest key) m ++ C) A.size (.digest key) = some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp [fits] at fit
  · simp [fits] at fit
  · simp [fits] at fit
  · simp only [fits, write, beq_iff_eq, Bool.and_eq_true] at fit
    obtain ⟨rfl, sized⟩ := fit
    simp only [write, Wire.read, ByteArray.size_append]
    rw [ite_eq_right (by omega), ← sized, extract_mid]
  · simp [fits] at fit

theorem read_bounded (A C : ByteArray) {key : Key} {most : ℕ} {m : Message}
    (fit : fits (.bounded key most) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.bounded key most) m ++ C) A.size (.bounded key most) =
      some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp [fits] at fit
  · simp [fits] at fit
  · simp [fits] at fit
  · simp only [fits, write, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq,
      ByteArray.size_append, size_leBytes] at fit
    obtain ⟨rfl, below, small⟩ := fit
    have front : A ++ (leBytes 4 v.size ++ v) ++ C = A ++ leBytes 4 v.size ++ (v ++ C) := by
      simp only [ByteArray.append_assoc]
    have back : A ++ (leBytes 4 v.size ++ v) ++ C = A ++ leBytes 4 v.size ++ v ++ C := by
      simp only [ByteArray.append_assoc]
    have length : Wire.number (A ++ (leBytes 4 v.size ++ v) ++ C) A.size 4 = v.size := by
      rw [front]
      exact number_leBytes A (v ++ C) (by simpa using small)
    have payload := extract_mid (A ++ leBytes 4 v.size) v C
    rw [ByteArray.size_append, size_leBytes, ← back] at payload
    simp only [write, Wire.read]
    simp only [ByteArray.size_append, size_leBytes, length]
    rw [ite_eq_right (by omega), ite_eq_right (by omega), payload]
  · simp [fits] at fit

theorem read_work (A C : ByteArray) {site : Site} {level bits : ℕ} {m : Message}
    (fit : fits (.work site level bits) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.work site level bits) m ++ C) A.size (.work site level bits) =
      some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp [fits] at fit
  · simp [fits] at fit
  · simp [fits] at fit
  · simp [fits] at fit
  · simp only [fits, write, nonceFits, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq,
      bne_iff_ne, ne_eq] at fit
    obtain ⟨-, nonzero, ⟨⟨pos, inside⟩, small⟩, rfl⟩ := fit
    simp only [write, Wire.read, nonzero, ↓reduceIte]
    rw [leb_lebBytes A C pos inside small]
    rfl

theorem read_foldNonce (A C : ByteArray) {level width : ℕ} {m : Message}
    (fit : fits (.foldNonce level width) m = true) (at_ : m.offset = A.size) :
    Wire.read (A ++ write (.foldNonce level width) m ++ C) A.size (.foldNonce level width) =
      some (some m) := by
  obtain ⟨offset, size, data⟩ := m
  simp only at at_
  subst at_
  rcases data with v | v | v | v | ⟨v, flag⟩
  · simp [fits] at fit
  · simp [fits] at fit
  · simp [fits] at fit
  · simp [fits] at fit
  · simp only [fits, write, nonceFits, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq] at fit
    obtain ⟨-, ⟨⟨⟨pos, inside⟩, small⟩, rfl⟩, below⟩ := fit
    simp only [write, Wire.read]
    rw [leb_lebBytes A C pos inside small]
    simp only [Option.bind_some, below, ↓reduceIte]

/-- `Wire.read` gives a fitting message back from its bytes at its offset. -/
theorem read_write (A C : ByteArray) {op : Op} {m : Message} (fit : fits op m = true)
    (at_ : m.offset = A.size) : Wire.read (A ++ write op m ++ C) A.size op = some (some m) := by
  cases op with
  | fields key count => exact read_fields A C fit at_
  | exts key count => exact read_exts A C fit at_
  | integer key => exact read_integer A C fit at_
  | digest key => exact read_digest A C fit at_
  | bounded key most => exact read_bounded A C fit at_
  | work site level bits => exact read_work A C fit at_
  | foldNonce level width => exact read_foldNonce A C fit at_
  | _ => simp [fits] at fit

end Read

end Encode

end NightstreamFPrime.Spec.Compression.Akita.Replay
