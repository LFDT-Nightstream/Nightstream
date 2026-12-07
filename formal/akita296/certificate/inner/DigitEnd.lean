import Bias
open PackedView
open NightstreamFPrime.Spec.Compression.Akita
namespace PackedView
theorem biasedByte (z : Int) (u : Fin 8) :
    balancedDigit 256 z u = ((z+9259542123273814144) / 256^u.val) % 256 - 128 := by
  rw [biasedDigit _ (by decide)]
  fin_cases u <;> norm_num [bias] <;> omega
end PackedView
