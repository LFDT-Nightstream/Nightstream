import NativeWire
import tests.Meta.AxiomAudit

namespace W24.NativeWire
open ProtogaLattice.Compression.Akita ProtogaLattice.Compression.Akita.Replay

set_option maxRecDepth 5000
theorem fieldRead_agrees (proof : ByteArray) (offset : Nat) :
    (fieldRead proof offset (proof.size - offset) true).map (fun t => #[t.1]) =
       Wire.fields proof offset 1 := by
  by_cases fits : proof.size < offset + 8 <;>
    by_cases canonical : (Wire.word proof offset).toNat < 18446744073709551557 <;>
    simp [fieldRead, Wire.fields, Fq.ofWord?, List.range_succ, fits, canonical, fieldModulus, ProtogaLattice.Params.v1Modulus,
      show (8 ≤ proof.size - offset) ↔ ¬ proof.size < offset + 8 by omega]

theorem extRead_agrees (proof : ByteArray) (offset : Nat) :
    (extRead proof offset (proof.size - offset) true false).map (fun t => #[t.1]) =
      Wire.exts proof offset 1 := by
  have modulus (n : Nat) : (n ≤ 18446744073709551556) ↔ n < 18446744073709551557 := by omega
  by_cases fits : proof.size < offset + 16 <;>
    by_cases real : (Wire.word proof offset).toNat < 18446744073709551557 <;>
    by_cases imag : (Wire.word proof (offset+8)).toNat < 18446744073709551557 <;>
    simp [extRead, Wire.exts, Wire.fields, Fq.ofWord?, List.range_succ,
      Array.emptyWithCapacity, fieldModulus, ProtogaLattice.Params.v1Modulus, modulus, real, imag, fits,
      show (8 ≤ proof.size - offset - 8) ↔ ¬ proof.size < offset + 16 by omega]
  constructor
  · omega
  · simp [show Array.range 1 = #[0] by decide +kernel]

theorem acceptedField {proof : ByteArray} {offset cursor left : Nat} {alive : Bool} {f : Fq}
    (success : fieldRead proof offset (proof.size - offset) alive = some (f,cursor,left)) :
    Wire.fields proof offset 1 = some #[f] ∧
      cursor = offset + 8 ∧ left = proof.size - offset - 8 := by
  cases alive <;> simp only [fieldRead, Bool.false_eq_true, false_and, ite_false, reduceCtorEq] at success
  split at success <;> simp_all
  obtain ⟨_,_,_⟩ := success
  rw [← fieldRead_agrees]
  simp_all [fieldRead]

theorem acceptedExtension {proof : ByteArray} {offset cursor left : Nat} {alive failed : Bool} {e : Ext}
    (success : extRead proof offset (proof.size - offset) alive failed = some (e,cursor,left)) :
    Wire.exts proof offset 1 = some #[e] ∧
      cursor = offset + 16 ∧ left = proof.size - offset - 16 := by
  cases alive <;> cases failed <;>
    simp only [extRead, Bool.false_eq_true, not_true_eq_false, false_and, and_false,
      ite_false, reduceCtorEq] at success
  split at success <;> simp_all
  obtain ⟨_,_,_⟩ := success
  rw [← extRead_agrees]
  simp_all [extRead]

#audit_axioms W24.NativeWire.acceptedField
#audit_axioms W24.NativeWire.acceptedExtension
#audit_axioms W24.NativeWire.fieldRead_agrees
#audit_axioms W24.NativeWire.extRead_agrees

end W24.NativeWire
