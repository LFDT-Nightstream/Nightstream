import NightstreamFPrime.Spec.Compression.Akita.Replay.Causal
import tests.Meta.AxiomAudit

namespace W24.NativeWire
open NightstreamFPrime.Spec.Compression.Akita.Replay

theorem wordBytes (proof : ByteArray) (offset : Nat) (fits : offset + 8 ≤ proof.size) :
    le64 (Wire.word proof offset).toNat = proof.extract offset (offset+8) := by
  apply ByteArray.ext
  apply Array.ext
  · simp [le64, ByteArray.data_extract, Array.size_extract, Nat.min_eq_left fits]
  intro i h h'
  have hi : i < 8 := by simpa [le64] using h
  simp only [ByteArray.data_extract, Array.getElem_extract]
  simp only [le64, Array.getElem_map, Array.getElem_range]
  have valid : offset+i < proof.data.size := by rw [ByteArray.size_data]; omega
  have right : proof.data[offset+i] = proof.get! (offset+i) := by
    show proof.data[offset+i] = proof.data[offset+i]!
    rw [getElem!_pos]
  rw [right]
  let b := fun k => proof.get! (offset+k)
  change ((Wire.word proof offset).toNat / 2^(8*i) % 256).toUInt8 = b i
  unfold Wire.word
  rw [(foldWord b (List.range 8) (by simp)).1]
  rw [show List.range 8 = [0,1,2,3,4,5,6,7] by rfl]
  have bounds := fun k => UInt8.toNat_lt (b k)
  have b0 := bounds 0; have b1 := bounds 1; have b2 := bounds 2; have b3 := bounds 3
  have b4 := bounds 4; have b5 := bounds 5; have b6 := bounds 6; have b7 := bounds 7
  apply UInt8.toNat.inj
  simp only [List.foldr_cons, List.foldr_nil, Nat.toUInt8, UInt8.toNat_ofNat']
  interval_cases i <;> norm_num <;> omega

#audit_axioms W24.NativeWire.wordBytes
end W24.NativeWire
