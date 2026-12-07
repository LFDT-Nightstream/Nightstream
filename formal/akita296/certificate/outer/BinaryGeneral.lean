import BinaryData
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24
open SeedCommit FinalRows
set_option maxHeartbeats 4500000
set_option maxRecDepth 12000
namespace BinaryReceipt

def afterBinary (d e : Nat) (matrix image : Array Fq) :=
  row e 1 128 (viewEntry matrix e 128 0) (bin d e image)

def reduced (d : Nat) (positive negative : Nat) : Array Fq :=
  Poly.ofFn d fun k => Fq.ofInt ((Kron.digit positive k : Int) - Kron.digit negative k -
    Kron.digit positive (k+d) + Kron.digit negative (k+d))

theorem binary (d e : Nat) (matrix image : Array Fq) (neg : Nat)
    (negative : packedProduct e 128 (viewEntry matrix e 128 0)
      (fun c j => (-(bin d e image c j)).toNat) = neg) :
    afterBinary d e matrix image = Poly.add e (Poly.zero e) (reduced e 0 neg) := by
  unfold afterBinary row
  simp only [Poly.sum,Nat.zero_mul,Nat.zero_add,smallProduct,binary_zero]
  rw [positive_zero, negative]
  rfl

end BinaryReceipt
