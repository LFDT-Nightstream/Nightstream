import NightstreamFPrime.Spec.Compression.Akita.Replay.Golomb
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The Golomb–Rice encoder of the response `z` of the terminal of the pinned Akita prover (Akita
revision `d50f700`: `akita-params/src/golomb_rice.rs`, `golomb_rice_encode_vec`,
`golomb_rice_encode_one_into`, `BitWriter`), and its round trip with `Golomb.decode`
(`Replay/Golomb.lean`).

- `Golomb.code rice n` is the bits of one value: `zigzag n / 2^rice` one bits, a zero bit, and the
  `rice` low bits of `zigzag n`, the least significant first. `Golomb.pack` puts the bits into
  bytes, the least significant bit of each byte first, with zero bits to the end of the last byte.
  `Golomb.encode P z` is the payload.
- `Golomb.valueFits P n` is the checks of `Golomb.one` on a value, and `Golomb.Fits P z` adds the
  count of values and the byte budget. `Golomb.decode_encode`: `decode` gives `z` back.
  `Golomb.valueFits_of_small`: a value of magnitude at most the bound and at most `i16::MAX` passes
  the checks. `Golomb.size_encode`: the length of the payload. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Golomb

/-- The bits of one value: `zigzag n / 2^rice` one bits, a zero bit, and the `rice` low bits of
`zigzag n`, the least significant first. -/
def code (rice : ℕ) (n : ℤ) : List Bool :=
  List.replicate (zigzag n / 2 ^ rice) true ++
    false :: (List.range rice).map fun j => zigzag n / 2 ^ j % 2 == 1

/-- Byte `j` of the bits, the least significant bit first. -/
def packByte (bits : Array Bool) (j : ℕ) : ℕ :=
  (List.range 8).foldr (fun k acc => 2 * acc + (bits.getD (8 * j + k) false).toNat) 0

/-- The bits as bytes, with zero bits to the end of the last byte. -/
def pack (bits : Array Bool) : ByteArray :=
  ByteArray.mk ((Array.range ((bits.size + 7) / 8)).map fun j => (packByte bits j).toUInt8)

/-- The payload of the values (`golomb_rice_encode_vec`). -/
def encode (P : Params) (z : Array ℤ) : ByteArray :=
  pack (z.toList.flatMap (code P.rice)).toArray

/-- The checks of `Golomb.one` on a value: its quotient, its zigzag width, its cap and `i16`. -/
def valueFits (P : Params) (n : ℤ) : Bool :=
  decide (zigzag n / 2 ^ P.rice ≤ P.maxQuotient) &&
    decide (-(2 ^ (P.width - 1) : ℤ) ≤ n ∧ n < 2 ^ (P.width - 1)) &&
    (P.cap.map fun cap => decide (n.natAbs ≤ cap)).getD true &&
    decide (-32768 ≤ n ∧ n ≤ 32767)

/-- `decode` gives `z` back from `encode P z`: the count, the checks of each value and the byte
budget of the payload. -/
def Fits (P : Params) (z : Array ℤ) : Bool :=
  z.size == P.count && z.all (valueFits P) && decide ((encode P z).size ≤ P.maxBytes)

section Bits

theorem testBit_foldr (f : ℕ → Bool) : ∀ (n s m : ℕ),
    ((List.range' s n).foldr (fun k acc => 2 * acc + (f k).toNat) 0).testBit m =
      if m < n then f (s + m) else false
  | 0, s, m => by simp
  | n + 1, s, 0 => by
      rw [List.range'_succ, List.foldr_cons, Nat.testBit_zero]
      generalize List.foldr _ 0 _ = X
      cases f s <;> simp
  | n + 1, s, m + 1 => by
      have half : ∀ X, (2 * X + (f s).toNat) / 2 = X := fun X => by
        cases f s <;> simp only [Bool.toNat_false, Bool.toNat_true] <;> omega
      rw [List.range'_succ, List.foldr_cons, Nat.testBit_add_one, half, testBit_foldr f n (s + 1) m,
        show s + 1 + m = s + (m + 1) by omega]
      simp

theorem foldr_lt (f : ℕ → Bool) : ∀ (n s : ℕ),
    (List.range' s n).foldr (fun k acc => 2 * acc + (f k).toNat) 0 < 2 ^ n
  | 0, s => by simp
  | n + 1, s => by
      have below := foldr_lt f n (s + 1)
      rw [List.range'_succ, List.foldr_cons, pow_succ]
      cases f s <;> simp <;> omega

theorem size_pack (bits : Array Bool) : (pack bits).size = (bits.size + 7) / 8 := by
  show ((Array.range _).map _).size = _
  simp

/-- Bit `i` of the bytes of `pack bits` is bit `i` of `bits`, and zero after the end. -/
theorem bit_pack (bits : Array Bool) (i : ℕ) : bit (pack bits) i = bits.getD i false := by
  unfold bit
  by_cases inside : i / 8 < (bits.size + 7) / 8
  · have get : (pack bits).get! (i / 8) = (packByte bits (i / 8)).toUInt8 := by
      show ((Array.range _).map _)[i / 8]! = _
      rw [getElem!_pos _ _ (by simpa using inside)]
      simp
    have small : packByte bits (i / 8) < 2 ^ 8 := by
      unfold packByte
      rw [List.range_eq_range']
      exact foldr_lt _ 8 0
    rw [get, Nat.toUInt8_eq, UInt8.toNat_ofNat', Nat.mod_eq_of_lt small, packByte,
      List.range_eq_range', testBit_foldr, ite_eq_left (Nat.mod_lt _ (by norm_num)), Nat.zero_add,
      Nat.div_add_mod]
  · have get : (pack bits).get! (i / 8) = default := by
      show ((Array.range _).map _)[i / 8]! = _
      rw [getElem!_neg _ _ (by simpa using inside)]
    have beyond : bits.size ≤ i := by omega
    rw [get, Array.getD_eq_getD_getElem?, Array.getElem?_eq_none beyond]
    show Nat.testBit (UInt8.toNat 0) (i % 8) = false
    simp

end Bits

section Code

theorem length_code (rice : ℕ) (n : ℤ) :
    (code rice n).length = zigzag n / 2 ^ rice + 1 + rice := by
  simp [code]
  ring

theorem code_one {rice : ℕ} {n : ℤ} {j : ℕ} (lt : j < zigzag n / 2 ^ rice) :
    (code rice n)[j]? = some true := by
  rw [code, List.getElem?_append_left (by simpa using lt), List.getElem?_replicate,
    ite_eq_left lt]

theorem code_stop (rice : ℕ) (n : ℤ) : (code rice n)[zigzag n / 2 ^ rice]? = some false := by
  rw [code, List.getElem?_append_right (by simp), List.length_replicate, Nat.sub_self]
  rfl

theorem code_low {rice : ℕ} {n : ℤ} {t : ℕ} (lt : t < rice) :
    (code rice n)[zigzag n / 2 ^ rice + 1 + t]? = some (zigzag n / 2 ^ t % 2 == 1) := by
  rw [code, List.getElem?_append_right (by simp; omega), List.length_replicate,
    show zigzag n / 2 ^ rice + 1 + t - zigzag n / 2 ^ rice = t + 1 by omega,
    List.getElem?_cons_succ, List.getElem?_map, List.getElem?_range lt]
  rfl

theorem unzigzag_zigzag (n : ℤ) {width : ℕ} (low : -(2 ^ (width - 1) : ℤ) ≤ n)
    (high : n < 2 ^ (width - 1)) : unzigzag (zigzag n) width = some n := by
  have back : (if zigzag n % 2 = 0 then ((zigzag n / 2 : ℕ) : ℤ)
      else -((zigzag n / 2 : ℕ) : ℤ) - 1) = n := by
    by_cases h : 0 ≤ n
    · simp only [zigzag, h, ↓reduceIte]
      split <;> omega
    · simp only [zigzag, h, ↓reduceIte]
      split <;> omega
  unfold unzigzag
  dsimp only
  rw [back]
  simp [low, high]

end Code

section Decode

theorem unary_run (bytes : ByteArray) (limit : ℕ) (S : ℕ → Bool)
    (bitsEq : ∀ i, bit bytes i = S i) : ∀ (q fuel pos run : ℕ), (∀ j < q, S (pos + j) = true) →
      S (pos + q) = false → pos + q < 8 * bytes.size → run + q ≤ limit → q < fuel →
      unary bytes limit fuel pos run = some (run + q, pos + q + 1)
  | _, 0, _, _, _, _, _, _, lt => absurd lt (Nat.not_lt_zero _)
  | 0, fuel + 1, pos, run, _, stop, room, _, _ => by
      have notEnd : ¬ 8 * bytes.size ≤ pos := by omega
      rw [Nat.add_zero] at stop
      simp only [unary, notEnd, bitsEq, stop, ↓reduceIte, Bool.false_eq_true]
      rfl
  | q + 1, fuel + 1, pos, run, ones, stop, room, cap, lt => by
      have notEnd : ¬ 8 * bytes.size ≤ pos := by omega
      have notLong : ¬ limit < run + 1 := by omega
      have first : S pos = true := by simpa using ones 0 (by omega)
      simp only [unary, notEnd, bitsEq, first, notLong, ↓reduceIte]
      rw [unary_run bytes limit S bitsEq q fuel (pos + 1) (run + 1)
        (fun j lt => by
          rw [show pos + 1 + j = pos + (j + 1) by omega]
          exact ones (j + 1) (by omega))
        (by rw [show pos + 1 + q = pos + (q + 1) by omega]; exact stop) (by omega) (by omega)
        (by omega),
        show run + 1 + q = run + (q + 1) by omega,
        show pos + 1 + q + 1 = pos + (q + 1) + 1 by omega]

theorem foldr_two (g : ℕ → ℕ) (init : ℕ) : ∀ l : List ℕ,
    l.foldr (fun j acc => 2 * acc + g j) init =
      init * 2 ^ l.length + l.foldr (fun j acc => 2 * acc + g j) 0
  | [] => by simp
  | a :: l => by
      simp only [List.foldr_cons, List.length_cons, foldr_two g init l, pow_succ]
      ring

theorem foldr_low (g : ℕ → ℕ) (r : ℕ) : ∀ k, (∀ j < k, g j = r / 2 ^ j % 2) →
    (List.range k).foldr (fun j acc => 2 * acc + g j) 0 = r % 2 ^ k
  | 0, _ => by simp [Nat.mod_one]
  | k + 1, digits => by
      simp only [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil]
      rw [foldr_two, List.length_range, foldr_low g r k (fun j lt => digits j (by omega)),
        digits k (by omega), Nat.mod_pow_succ]
      ring

theorem bits_read (bytes : ByteArray) (S : ℕ → Bool) (bitsEq : ∀ i, bit bytes i = S i)
    (pos count r : ℕ) (digits : ∀ j < count, S (pos + j) = (r / 2 ^ j % 2 == 1))
    (room : pos + count ≤ 8 * bytes.size) : bits bytes pos count = some (r % 2 ^ count) := by
  unfold bits
  rw [ite_eq_right (by omega)]
  congr 1
  apply foldr_low
  intro j lt
  rw [bitsEq, digits j lt]
  have below : r / 2 ^ j % 2 < 2 := Nat.mod_lt _ (by norm_num)
  generalize r / 2 ^ j % 2 = x at below ⊢
  rcases x with _ | _ | x
  · rfl
  · rfl
  · omega

/-- `one` reads a fitting value back from its code. -/
theorem one_code (P : Params) (bytes : ByteArray) (S : ℕ → Bool) (bitsEq : ∀ i, bit bytes i = S i)
    (pos : ℕ) (n : ℤ) (fit : valueFits P n = true)
    (stream : ∀ j < (code P.rice n).length, S (pos + j) = ((code P.rice n)[j]?).getD false)
    (room : pos + (code P.rice n).length ≤ 8 * bytes.size) :
    one P bytes pos = some (n, pos + (code P.rice n).length) := by
  simp only [valueFits, Bool.and_eq_true, decide_eq_true_eq] at fit
  obtain ⟨⟨⟨quotient, low, high⟩, capped⟩, i16⟩ := fit
  have length := length_code P.rice n
  have un : unary bytes P.maxQuotient (P.maxQuotient + 1) pos 0 =
      some (zigzag n / 2 ^ P.rice, pos + zigzag n / 2 ^ P.rice + 1) := by
    have run := unary_run bytes P.maxQuotient S bitsEq (zigzag n / 2 ^ P.rice) (P.maxQuotient + 1)
      pos 0 (fun j lt => by rw [stream j (by omega), code_one lt]; rfl)
      (by rw [stream _ (by omega), code_stop]; rfl) (by omega) (by omega) (by omega)
    rw [Nat.zero_add] at run
    exact run
  have rem : bits bytes (pos + zigzag n / 2 ^ P.rice + 1) P.rice =
      some (zigzag n % 2 ^ P.rice) := by
    refine bits_read bytes S bitsEq _ P.rice (zigzag n) (fun j lt => ?_) (by omega)
    rw [show pos + zigzag n / 2 ^ P.rice + 1 + j = pos + (zigzag n / 2 ^ P.rice + 1 + j) by omega,
      stream _ (by omega), code_low lt]
    rfl
  have total : zigzag n / 2 ^ P.rice * 2 ^ P.rice + zigzag n % 2 ^ P.rice = zigzag n := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod _ _
  have capOk : (P.cap.map fun cap => decide (cap < n.natAbs)).getD false = false := by
    cases hc : P.cap with
    | none => rfl
    | some c =>
        simp only [hc, Option.map_some, Option.getD_some, decide_eq_true_eq] at capped
        simp only [Option.map_some, Option.getD_some, decide_eq_false_iff_not, not_lt]
        exact capped
  have inRange : ¬ (n < -32768 ∨ 32767 < n) := by omega
  unfold one
  simp only [un, rem, Option.bind_eq_bind, Option.bind_some, total, unzigzag_zigzag n low high,
    capOk, Bool.false_eq_true, ↓reduceIte, inRange, length]
  congr 2
  omega

theorem many_codes (P : Params) (bytes : ByteArray) (S : ℕ → Bool)
    (bitsEq : ∀ i, bit bytes i = S i) : ∀ (ns : List ℤ) (pos : ℕ) (out : Array ℤ),
      (∀ n ∈ ns, valueFits P n = true) →
      (∀ j, S (pos + j) = ((ns.flatMap (code P.rice))[j]?).getD false) →
      pos + (ns.flatMap (code P.rice)).length ≤ 8 * bytes.size →
      many P bytes ns.length pos out =
        some (out ++ ns.toArray, pos + (ns.flatMap (code P.rice)).length)
  | [], pos, out, _, _, _ => by simp [many]
  | n :: ns, pos, out, fit, stream, room => by
      have split : (n :: ns).flatMap (code P.rice) = code P.rice n ++ ns.flatMap (code P.rice) :=
        List.flatMap_cons
      rw [split] at stream room
      rw [split]
      rw [List.length_append] at room
      have first := one_code P bytes S bitsEq pos n (fit n List.mem_cons_self)
        (fun j lt => by rw [stream j, List.getElem?_append_left lt]) (by omega)
      have rest := many_codes P bytes S bitsEq ns (pos + (code P.rice n).length) (out.push n)
        (fun m member => fit m (List.mem_cons_of_mem n member))
        (fun j => by
          rw [Nat.add_assoc, stream, List.getElem?_append_right (by omega),
            Nat.add_sub_cancel_left])
        (by omega)
      simp only [List.length_cons, many, first, Option.bind_eq_bind, Option.bind_some, rest,
        List.length_append, Nat.add_assoc]
      simp

/-- `decode` gives the values back from their payload. -/
theorem decode_encode {P : Params} {z : Array ℤ} (fit : Fits P z = true) :
    decode P (encode P z) = some z := by
  simp only [Fits, Bool.and_eq_true, beq_iff_eq, Array.all_eq_true, decide_eq_true_eq] at fit
  obtain ⟨⟨count, each⟩, budget⟩ := fit
  have bitsEq : ∀ i, bit (encode P z) i =
      (((z.toList.flatMap (code P.rice)))[i]?).getD false := by
    intro i
    rw [encode, bit_pack, Array.getD_eq_getD_getElem?, List.getElem?_toArray]
  have sizeE : (encode P z).size = ((z.toList.flatMap (code P.rice)).length + 7) / 8 := by
    rw [encode, size_pack, List.size_toArray]
  have run := many_codes P (encode P z) _ bitsEq z.toList 0 #[]
    (fun n member => by
      obtain ⟨i, lt, rfl⟩ := Array.mem_iff_getElem.mp (Array.mem_toList_iff.mp member)
      exact each i lt)
    (fun j => by rw [Nat.zero_add]) (by rw [sizeE]; omega)
  rw [Array.length_toList, count] at run
  have notBig : ¬ P.maxBytes < (encode P z).size := by omega
  have pad : ((0 + (z.toList.flatMap (code P.rice)).length) + 7) / 8 * 8 =
      8 * (encode P z).size := by
    rw [sizeE, Nat.zero_add, Nat.mul_comm]
  have zeros : ((List.range (8 * (encode P z).size -
      (0 + (z.toList.flatMap (code P.rice)).length))).all fun j =>
        !bit (encode P z) (0 + (z.toList.flatMap (code P.rice)).length + j)) = true := by
    rw [List.all_eq_true]
    intro j _
    rw [bitsEq, List.getElem?_eq_none (by omega)]
    rfl
  unfold decode
  simp only [notBig, ↓reduceIte, Array.emptyWithCapacity_eq, run, Option.bind_eq_bind,
    Option.bind_some, pad, zeros, and_self]
  simp

/-- The length of the payload: the codes of the values, to whole bytes. -/
theorem size_encode (P : Params) (z : Array ℤ) :
    (encode P z).size =
      ((z.toList.map fun n => zigzag n / 2 ^ P.rice + 1 + P.rice).sum + 7) / 8 := by
  rw [encode, size_pack, List.size_toArray, List.length_flatMap]
  simp only [length_code]

end Decode

section Small

theorem zigzag_le (n : ℤ) : zigzag n ≤ 2 * n.natAbs := by
  unfold zigzag
  split <;> omega

/-- A value of magnitude at most the bound of the parameters and at most `i16::MAX` passes the
checks of `one`. -/
theorem valueFits_of_small {P : Params} {n : ℤ} (bounded : n.natAbs ≤ P.bound)
    (i16 : n.natAbs ≤ 32767) : valueFits P n = true := by
  have quotient : zigzag n / 2 ^ P.rice ≤ P.maxQuotient := by
    unfold Params.maxQuotient
    apply Nat.div_le_div_right
    have top : zigzag (P.bound : ℤ) = 2 * P.bound := by
      unfold zigzag
      simp
    rw [top]
    have := zigzag_le n
    omega
  have width : -(2 ^ (P.width - 1) : ℤ) ≤ n ∧ n < 2 ^ (P.width - 1) := by
    unfold Params.width
    split
    · rename_i zero
      rw [zero] at bounded
      simp only [Nat.sub_self, pow_zero]
      omega
    · have below := Nat.lt_size_self P.bound
      rw [Nat.add_sub_cancel]
      have cast : ((P.bound : ℕ) : ℤ) < 2 ^ Nat.size P.bound := by exact_mod_cast below
      omega
  have capped : (P.cap.map fun cap => decide (n.natAbs ≤ cap)).getD true = true := by
    cases hc : P.cap with
    | none => rfl
    | some c =>
        simp only [Params.bound, hc, Option.getD_some] at bounded
        simp [bounded]
  simp only [valueFits, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨⟨⟨quotient, width⟩, capped⟩, by omega, by omega⟩

end Small

end Golomb

end NightstreamFPrime.Spec.Compression.Akita.Replay
