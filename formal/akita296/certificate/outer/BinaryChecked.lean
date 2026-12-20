import BinaryRow32
import BinaryRow64
import RegistryEq
open NightstreamFPrime.Spec.Compression.Akita.Replay ProtogaLattice.Akita.Fresh24 FinalRows
namespace BinaryReceipt
theorem checked (matrix : Array Fq)
    (inputs : ∀ i < 8192, Poly.get matrix i = access MatrixWords.source i) :
    afterBinary 64 32 matrix (afterBinary 128 64 matrix outer) = verifierRows := by
  rw [row64 matrix inputs, row32 matrix (fun i hi => inputs i (by omega))]
  exact registryEq

#audit_axioms BinaryReceipt.checked
end BinaryReceipt
