import InnerCalc
open NightstreamFPrime.Spec.Compression.Akita.Replay
namespace Inner32
set_option maxRecDepth 9000
set_option maxHeartbeats 1500000
def reduced (p n i : Nat) := Fq.ofInt ((Kron.digit p i : Int) - Kron.digit n i -
  Kron.digit p (i+512) + Kron.digit n (i+512))
def sumAt (pos neg : Nat → Nat) (i : Nat) : Nat → Fq
  | 0 => Fq.zero
  | g+1 => (sumAt pos neg i g).add (reduced (pos g) (neg g) i)
theorem sumGet (pos neg : Nat → Nat) (i g : Nat) (hi : i<512) :
    Poly.get (Poly.sum 512 (fun k => Poly.ofFn 512 (reduced (pos k) (neg k))) g) i = sumAt pos neg i g := by
  induction g with
  | zero => exact Poly.get_ofFn _ hi
  | succ n ih =>
    simp only [Poly.sum,Poly.add,Poly.get_ofFn _ hi, sumAt,ih]
def rowOk (b r : Nat) (pos neg : Nat → Nat) (n : Nat) :=
  (List.range 16).all fun k => decide ((sumAt pos neg (16*n+k) 4) =
    ⟨(Kron.digit (InnerData.packed b r) (16*n+k)).toUInt64⟩)
end Inner32
