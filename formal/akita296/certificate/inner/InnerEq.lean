import SignLaw
import WordBounds
import RowChecker
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24.SeedCommit PackedView
namespace Inner32
set_option maxRecDepth 10000
set_option maxHeartbeats 2200000
attribute [local irreducible] MatrixWords.source MatrixWords.whole az ones

def keyView (r c : Nat) := viewEntry (MatrixWords.whole.extract 0 524288) 512 512 r c
def src (b c j : Nat) :=
  balancedDigit 256 (lift 256 8 (Poly.get MatrixWords.whole ((b*64+c/8)*512+j)).toZq) (c%8)

theorem src_get (k j : Nat) (pos : k < 2048) (hj : j < 512) :
    Poly.get MatrixWords.whole (k*512+j) = ⟨(Kron.digit (MatrixWords.source k) j).toUInt64⟩ := by
  rw [MatrixWords.whole, PackedView.whole, Poly.get_ofFn _ (by omega)]
  have eq : (k*512+j)/512=k := by omega
  rw [eq,show (k*512+j)%512=j by omega]

theorem packKey (r c : Nat) (hr : r<2) (hc : c<512) :
    Kron.packFast (fun j => (Poly.get (keyView r c) j).word.toNat) 512 0 = MatrixWords.source (512*r+c) := by
  let col := 512*r+c
  have co := keyBound (allKeys col (by dsimp [col];omega))
  apply fastEq _ _ _ co.1.fits
  intro i hi
  have idx : (r*512+c)*512+i <524288 := by omega
  rw [keyView,MatrixWords.whole,key_get _ _ _ _ _ _ _ _ hi idx (by decide),coeffs,Poly.get_ofFn _ hi]
  rw [Nat.mul_comm r 512]
  exact Nat.mod_eq_of_lt (co.1.small _ hi)

theorem packDigit (b c : Nat) (hb : b<32) (hc : c<512) (neg : Bool) :
    Kron.packFast (fun j => (if neg then -src b c j else src b c j).toNat) 512 0 =
      az (MatrixWords.source (64*b+c/8)) (c%8) neg := by
  let u : Fin 8 := ⟨c%8,Nat.mod_lt _ (by decide)⟩
  have co := keyBound (allKeys (64*b+c/8) (by omega))
  apply fastEq _ _ _ (az_fits u neg)
  intro i hi
  rw [src,src_get _ _ (by omega) hi,Nat.mul_comm b 64]
  exact (az_scalar co.1 hi (co.2 i hi) u neg).symm

theorem sumProduct_eq (b r g : Nat) (neg : Bool) (n : Nat) :
    sumProduct b r g neg n = Kron.sumNat (columnProduct b r g · neg) n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumProduct,Kron.sumNat,ih,Nat.add_comm]

theorem group (b r g : Nat) (hb : b<32) (hr : r<2) (hg : g<4) (neg : Bool) :
    packedProduct 512 128 (fun c => keyView r (g*128+c))
      (fun c j => (if neg then -src b (g*128+c) j else src b (g*128+c) j).toNat)
      = sumProduct b r g neg 128 := by
  rw [sumProduct_eq]
  apply dot (ak:=fun c => MatrixWords.source (512*r + (128*g+c)))
    (zk:=fun c => az (MatrixWords.source (64*b+(128*g+c)/8)) ((128*g+c)%8) neg)
  · intro c hc
    rw [Nat.mul_comm g 128]
    exact packKey _ _ hr (by omega)
  · intro c hc
    rw [Nat.mul_comm g 128]
    exact packDigit _ _ hb (by omega) neg

theorem innerRow (b r : Nat) (hb : b<32) (hr : r<2) (pos neg : Nat → Nat)
    (posOk : ∀ g < 4, sumProduct b r g false 128 = pos g)
    (negOk : ∀ g < 4, sumProduct b r g true 128 = neg g)
    (result : Poly.sum 512 (fun k => Poly.ofFn 512 (reduced (pos k) (neg k))) 4 = InnerData.image b r) :
    row 512 4 128 (keyView r) (src b) = InnerData.image b r := by
  refine Eq.trans ?_ result
  have eq (g : Nat) (hg : g<4) :
      smallProduct 512 128 (fun c => keyView r (g*128+c)) (fun c => src b (g*128+c)) =
      Poly.ofFn 512 (reduced (pos g) (neg g)) := by
    have pp := (group b r g hb hr hg false).trans (posOk g hg)
    have nn := (group b r g hb hr hg true).trans (negOk g hg)
    unfold smallProduct reduced
    simp only [Bool.false_eq_true,↓reduceIte] at pp nn
    rw [pp,nn]
  unfold row
  simp only [Poly.sum,eq 0 (by decide),eq 1 (by decide),eq 2 (by decide),eq 3 (by decide)]
end Inner32
