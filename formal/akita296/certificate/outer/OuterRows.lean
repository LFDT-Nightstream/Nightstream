import OuterRefine
import BinaryGeneral
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24.SeedCommit
open FinalRows OuterReceipt Nibble32
namespace OuterRows
set_option maxRecDepth 12000
set_option maxHeartbeats 2500000
def matrix := MatrixWords.whole.extract 0 524288
theorem matrixWords (i : Nat) (hi : i < 524288) : Poly.get matrix i = access MatrixWords.source i := by
  rw [matrix,PackedView.extract_get _ _ hi (by simp [MatrixWords.whole,PackedView.whole,Poly.size_ofFn]),
      MatrixWords.whole,PackedView.whole,Poly.get_ofFn _ (by omega)]
  rfl

def piece (g : Nat) := smallProduct 128 512 (fun c => viewEntry matrix 128 4096 0 (g*512+c))
    (fun c => fromImages InnerData.image (g*512+c))
theorem productEq (g : Nat) (hg : g < 8) (neg : Bool) :
    packedProduct 128 512 (fun c => viewEntry matrix 128 4096 0 (g*512+c))
        (fun c j => let z := fromImages InnerData.image (g*512+c) j; (if neg then -z else z).toNat)
      = dotTotal (g*512) neg 512 := by
  have start : g*512+512 ≤ 4096 := by omega
  refine (offsetProduct matrix MatrixWords.source 128 4096 512 (g*512)
    (fun c j => let z := fromImages InnerData.image c j; (if neg then -z else z).toNat)
    (fun c j => let z := fastDigit c j; (if neg then -z else z).toNat)
    (fun i h => matrixWords i (by omega)) ?_).trans (total _ _ start neg)
  intro c hc j hj
  rw [digit_eq _ _ (by omega) hj]

theorem pieceEq (g : Nat) (hg : g < 8) (pos neg : Nat)
    (positive : dotTotal (g*512) false 512 = pos)
    (negative : dotTotal (g*512) true 512 = neg) :
    piece g = BinaryReceipt.reduced 128 pos neg := by
  have h1 := (productEq g hg false).trans positive
  have h2 := (productEq g hg true).trans negative
  simp only [Bool.false_eq_true, ↓reduceIte] at h1 h2
  unfold piece smallProduct
  rw [h1,h2]
  rfl
end OuterRows
