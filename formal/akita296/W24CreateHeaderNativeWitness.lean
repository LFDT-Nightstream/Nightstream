import W24Application
import NightstreamFPrime.Spec.Compression.Akita.Replay.Readback

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable def witnessPayload (x : ByteArray) : Starstream.Payload := fun i =>
  payloadOf (root.shape i).chain _ _ (commitmentRows x (payloadCoefficients (root.shape i)))

private theorem coefficient (x : ByteArray) (offset : ℕ) (size : x.size = offset + 8 * 32)
    (i : Fin 32) (small : (Replay.Wire.word x (offset + 8 * i.val)).toNat <
      NightstreamFPrime.Spec.fieldModulus) :
    (coeff (witnessPayload x 0 (0 : Fin 1)) i.val).val =
      (Replay.Wire.word x (offset + 8 * i.val)).toNat := by
  change (coeff (ringOf 32 (commitmentRows x 32) 0) i.val).val = _
  rw [ringOf, coeff_ofCoeffs _ i.isLt]
  have count : (commitmentRows x 32).size = 32 := by simp [commitmentRows]
  rw [chunk, List.getD_eq_getElem _ _ (by simp [count]), Array.getElem_toList,
    Array.getElem_extract]
  simp only [commitmentRows, Array.getElem_map, Array.getElem_range, Nat.mul_zero, Nat.zero_add, Fq.toZq, size, Nat.add_sub_cancel]
  exact ZMod.val_natCast_of_lt small

private theorem witness_coeff (x : ByteArray) (hx : DirectBytes.CanonicalW x) (i : Fin 32) :
    (coeff (witnessPayload x 0 (0 : Fin 1)) i.val).val =
      (Replay.Wire.word x (groupShape.header.size + 8 * i.val)).toNat :=
  coefficient x groupShape.header.size hx.1 i (hx.2.2 i)

private theorem digit_unique (a b : ℕ → UInt8) (js : List ℕ)
    (eq : js.foldr (fun j n => n * 256 + (a j).toNat) 0 =
      js.foldr (fun j n => n * 256 + (b j).toNat) 0) :
    ∀ j ∈ js, a j = b j := by
  induction js with
  | nil => simp
  | cons i js ih =>
    rw [List.foldr_cons, List.foldr_cons] at eq
    have ha := UInt8.toNat_lt (a i)
    have hb := UInt8.toNat_lt (b i)
    intro j hj
    rcases List.mem_cons.mp hj with rfl | mem
    · exact UInt8.toNat.inj (by omega)
    · exact ih (by omega) j mem

private theorem word_byte {x y : ByteArray} {p : ℕ}
    (eq : (Replay.Wire.word x p).toNat = (Replay.Wire.word y p).toNat) (j : ℕ) (hj : j < 8) :
    x.get! (p + j) = y.get! (p + j) := by
  let f := fun (z : ByteArray) (k : ℕ) => z.get! (p + k)
  unfold Replay.Wire.word at eq
  rw [(foldWord (f x) (List.range 8) (by simp)).1,
    (foldWord (f y) (List.range 8) (by simp)).1] at eq
  exact digit_unique (f x) (f y) _ eq j (List.mem_range.mpr hj)

theorem witness_eq {x y : ByteArray} (hx : DirectBytes.CanonicalW x)
    (hy : DirectBytes.CanonicalW y) (eq : witnessPayload x = witnessPayload y) : x = y := by
  apply ByteArray.ext
  apply Array.ext
  · rw [ByteArray.size_data, ByteArray.size_data, hx.1, hy.1]
  intro i hi hi'
  by_cases inside : i < groupShape.header.size
  · have header := hx.2.1.trans hy.2.1.symm
    rw [ByteArray.data_extract, ByteArray.data_extract] at header
    have byte := congrArg (fun a => a[i]?) header
    simp only [Array.getElem?_extract, Nat.sub_zero, lt_min_iff, inside, hi, hi', and_self, ↓reduceIte, Nat.zero_add,
      Array.getElem?_eq_getElem hi, Array.getElem?_eq_getElem hi'] at byte
    exact Option.some.inj byte
  let j := i - groupShape.header.size
  have bound : j < 8 * 32 := by
    have size : x.data.size = groupShape.header.size + 8 * 32 := ByteArray.size_data.trans hx.1
    unfold j
    omega
  let k : Fin 32 := ⟨j / 8, by omega⟩
  have same := witness_coeff x hx k
  rw [eq, witness_coeff y hy] at same
  have byte := word_byte same.symm (j % 8) (by omega)
  rw [show groupShape.header.size + 8 * k.val + j % 8 = i by unfold k j; dsimp; omega] at byte
  change x.data[i]! = y.data[i]! at byte
  rwa [getElem!_pos x.data i hi, getElem!_pos y.data i hi'] at byte

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.witness_eq
