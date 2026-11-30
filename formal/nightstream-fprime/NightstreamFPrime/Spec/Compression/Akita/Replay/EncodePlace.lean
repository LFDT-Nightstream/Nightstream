import Mathlib.Data.Nat.Size
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeProof

/-! The messages of an honest Akita opening proof from the data of its reading operations (Akita
revision `d50f700`): each message at the offset of the sum of the sizes before it, and each nonce
in its shortest LEB128 form (`NonceAtom::wire`, `SpongePow`).

- `Encode.place ops at_ ds` gives the messages of the data `ds` of the reading operations of
  `ops` in order, from the offset `at_` (`Encode.messageOf`).
- `Encode.dataFits op d` is the honest form of the data of one operation: the count of the
  operation, canonical words, `E_resp` below `2^128`, a digest of 32 bytes, a payload of at most
  `max` bytes, a canonical work nonce below `2^(bits + 7)` and a canonical response nonce below
  `2^32`. `Encode.DataFit ops ds` holds when each datum fits its reading operation.
- `Encode.fit_place`: these messages fit the script (`Encode.Fit`), so `decode_encode` gives them
  back from `encodeProof` (`decode_encode_place`). `Encode.dataFit_integer` is a closed instance of
  `Encode.DataFit`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Encode

/-- The length of the shortest LEB128 form of `value`. -/
def lebLength (value : ℕ) : ℕ := max 1 ((Nat.size value + 6) / 7)

/-- The message of the datum `d` of the operation `op` at the offset `at_`: the size of its bytes,
and for a nonce the length of its shortest LEB128 form. -/
def messageOf (op : Op) (at_ : ℕ) (d : Data) : Message :=
  ⟨at_, (match d with
    | .nonce v _ => lebLength v
    | _ => (write op ⟨at_, 0, d⟩).size), d⟩

/-- The messages of the data `ds` of the reading operations of `ops` in order, from `at_`. -/
def place : List Op → ℕ → List Data → List Message
  | [], _, _ => []
  | op :: ops, at_, ds =>
      if reads op then
        match ds with
        | [] => []
        | d :: ds => messageOf op at_ d :: place ops (at_ + (messageOf op at_ d).size) ds
      else place ops at_ ds

/-- The honest form of the datum of one reading operation. -/
def dataFits (op : Op) (d : Data) : Bool :=
  match op, d with
  | .fields _ count, .fields v => v.size == count && v.all canonical
  | .exts _ count, .exts v => v.size == count && v.all fun e => canonical e.c0 && canonical e.c1
  | .integer _, .integer v => decide (v < 2 ^ 128)
  | .digest _, .bytes v => v.size == 32
  | .bounded _ most, .bytes v => decide (v.size ≤ most) && decide (v.size < 2 ^ 32)
  | .work _ _ bits, .nonce v flag => bits != 0 && flag && decide (v < 2 ^ (bits + 7))
  | .foldNonce .., .nonce v flag => flag && decide (v < 2 ^ 32)
  | _, _ => false

/-- The data `ds` are the data of the reading operations of `ops` in order, each in its honest
form. -/
def dataFitsFrom : List Op → List Data → Bool
  | [], ds => ds.isEmpty
  | op :: ops, ds =>
      if reads op then
        match ds with
        | [] => false
        | d :: ds => dataFits op d && dataFitsFrom ops ds
      else dataFitsFrom ops ds

def DataFit (ops : Array Op) (data : List Data) : Prop := dataFitsFrom ops.toList data = true

theorem lebLength_pos (value : ℕ) : 0 < lebLength value := by
  unfold lebLength
  omega

theorem lt_lebLength (value : ℕ) : value < 2 ^ (7 * lebLength value) := by
  have size := Nat.lt_size_self value
  have up : Nat.size value ≤ 7 * lebLength value := by
    unfold lebLength
    omega
  exact lt_of_lt_of_le size (Nat.pow_le_pow_right (by norm_num) up)

theorem lebLength_le {value most : ℕ} (pos : 0 < most) (small : value < 2 ^ (7 * most)) :
    lebLength value ≤ most := by
  have size := Nat.size_le.mpr small
  unfold lebLength
  omega

theorem lebCanonical_lebLength (value : ℕ) : lebCanonical value (lebLength value) = true := by
  unfold lebCanonical
  by_cases one : lebLength value = 1
  · simp [one]
  · have long : 7 * (lebLength value - 1) < Nat.size value := by
      unfold lebLength at one ⊢
      omega
    have low : 2 ^ (7 * (lebLength value - 1)) ≤ value := Nat.lt_size.mp long
    have high := lt_lebLength value
    have power : 2 ^ (7 * lebLength value) = 2 ^ (7 * (lebLength value - 1)) * 128 := by
      rw [show 7 * lebLength value = 7 * (lebLength value - 1) + 7 by
        have := lebLength_pos value
        omega, pow_add]
      norm_num
    have positive : 0 < 2 ^ (7 * (lebLength value - 1)) := by positivity
    have top : 1 ≤ value / 2 ^ (7 * (lebLength value - 1)) :=
      (Nat.le_div_iff_mul_le positive).mpr (by omega)
    have below : value / 2 ^ (7 * (lebLength value - 1)) < 128 :=
      (Nat.div_lt_iff_lt_mul positive).mpr (by rw [Nat.mul_comm, ← power]; exact high)
    simp only [Bool.or_eq_true, beq_iff_eq, one, false_or, bne_iff_ne, ne_eq,
      Nat.mod_eq_of_lt below]
    omega

/-- The message of an honest datum fits its operation. -/
theorem fits_messageOf {op : Op} {d : Data} (fit : dataFits op d = true) (at_ : ℕ) :
    fits op (messageOf op at_ d) = true := by
  cases op <;> cases d <;> simp only [dataFits, Bool.false_eq_true] at fit
  all_goals simp only [fits, messageOf, write, Bool.and_eq_true, beq_iff_eq] at fit ⊢
  · exact ⟨trivial, fit⟩
  · exact ⟨trivial, fit⟩
  · exact ⟨trivial, fit⟩
  · exact ⟨trivial, fit⟩
  · exact ⟨trivial, fit⟩
  · rename_i site level bits v flag
    simp only [bne_iff_ne, ne_eq, decide_eq_true_eq] at fit
    obtain ⟨⟨nonzero, rfl⟩, small⟩ := fit
    refine ⟨by rw [size_lebBytes], by simpa using nonzero, ?_⟩
    simp only [nonceFits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
    refine ⟨⟨⟨lebLength_pos v, lebLength_le (by omega) ?_⟩, lt_lebLength v⟩,
      (lebCanonical_lebLength v).symm⟩
    exact lt_of_lt_of_le small (Nat.pow_le_pow_right (by norm_num) (by omega))
  · rename_i level width v flag
    simp only [decide_eq_true_eq] at fit
    obtain ⟨rfl, small⟩ := fit
    refine ⟨by rw [size_lebBytes], ?_, decide_eq_true small⟩
    simp only [nonceFits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
    refine ⟨⟨⟨lebLength_pos v, lebLength_le (by omega) ?_⟩, lt_lebLength v⟩,
      (lebCanonical_lebLength v).symm⟩
    exact lt_of_lt_of_le small (Nat.pow_le_pow_right (by norm_num) (by omega))

theorem fitsFrom_place : ∀ (ops : List Op) (at_ : ℕ) (ds : List Data),
    dataFitsFrom ops ds = true → fitsFrom ops at_ (place ops at_ ds) = true
  | [], _, ds, fit => by
      simp only [dataFitsFrom, List.isEmpty_iff] at fit
      simp [place, fitsFrom]
  | op :: ops, at_, ds, fit => by
      by_cases r : reads op = true
      · cases ds with
        | nil => simp [dataFitsFrom, r] at fit
        | cons d ds =>
            simp only [dataFitsFrom, r, ↓reduceIte, Bool.and_eq_true] at fit
            simp only [place, fitsFrom, r, ↓reduceIte, Bool.and_eq_true, beq_iff_eq]
            exact ⟨⟨rfl, fits_messageOf fit.1 at_⟩, fitsFrom_place ops _ ds fit.2⟩
      · have silent : reads op = false := by simpa using r
        simp only [dataFitsFrom, silent, Bool.false_eq_true, ↓reduceIte] at fit
        simp only [place, fitsFrom, silent, Bool.false_eq_true, ↓reduceIte]
        exact fitsFrom_place ops at_ ds fit

/-- The messages of honest data fit the script. -/
theorem fit_place {ops : Array Op} {data : List Data} (fit : DataFit ops data) :
    Fit ops (place ops.toList 0 data).toArray := by
  unfold Fit
  rw [List.toList_toArray]
  exact fitsFrom_place ops.toList 0 data fit

/-- A closed instance of `Encode.DataFit`: one `E_resp` of value zero. -/
theorem dataFit_integer (key : Key) : DataFit #[.integer key] [.integer 0] := by
  simp [DataFit, dataFitsFrom, dataFits, reads]

end Encode

/-- `decode` gives the messages of honest data back from `encodeProof`, with no byte left. -/
theorem decode_encode_place {ops : Array Op} {data : List Data} (fit : Encode.DataFit ops data) :
    decode ops (encodeProof ops (Encode.place ops.toList 0 data).toArray) =
      .ok ((Encode.place ops.toList 0 data).toArray, 0) :=
  decode_encode (Encode.fit_place fit)

end NightstreamFPrime.Spec.Compression.Akita.Replay
