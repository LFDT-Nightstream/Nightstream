import KeyView
import Fresh24SetupCommit

open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24.SeedCommit

namespace FinalRows

def access (columns : Nat → Nat) (i : Nat) : Fq :=
  ⟨(Kron.digit (columns (i / 512)) (i % 512)).toUInt64⟩

def term (d : Nat) (key : Nat → Fq) (z : Nat → Nat → Nat) (c : Nat) : Nat :=
  Kron.packFast (fun j => (key (c*d+j)).word.toNat) d 0 * Kron.packFast (z c) d 0

def portion (f : Nat → Nat) (start n : Nat) := Kron.sumNat (fun i => f (start+i)) n

theorem portion_join (f : Nat → Nat) (s a b : Nat) :
    portion f s (a+b) = portion f s a + portion f (s+a) b := by
  unfold portion
  induction b with
  | zero => simp [Kron.sumNat]
  | succ b ih =>
    change Kron.sumNat _ (a+b) + f (s+(a+b)) = _ + (Kron.sumNat _ b + f ((s+a)+b))
    rw [ih]
    simp only [Nat.add_assoc]

theorem product (matrix : Array Fq) (cols : Nat → Nat) (d n : Nat) (z : Nat → Nat → Nat)
    (h : ∀ i < n*d, Poly.get matrix i = access cols i) :
    packedProduct d n (viewEntry matrix d n 0) z = portion (term d (access cols) z) 0 n := by
  simp only [packedProduct,portion,term,Kron.sumNat_eq,Nat.zero_add]
  apply Finset.sum_congr rfl
  intro c hc
  have lt := Finset.mem_range.mp hc
  congr 1
  simp only [Kron.packFast_eq,Nat.mul_zero,Nat.add_zero]
  apply Finset.sum_congr rfl
  intro j hj
  have inside := Finset.mem_range.mp hj
  rw [viewEntry, Poly.ring, Poly.get_ofFn _ inside, Nat.zero_mul, Nat.zero_add,
    h _ (by have := Nat.mul_le_mul_right d (Nat.succ_le_of_lt lt); rw [Nat.succ_mul] at this; omega)]

def bin (d e : Nat) (image : Array Fq) (c j : Nat) : Int :=
  let addr := c*e+j
  let x := Poly.get image (addr%d)
  if addr / d < NightstreamFPrime.Spec.Compression.Akita.binaryDigits ∧
    (-x.toZq).val / 2 ^ (addr/d) % 2 = 1 then -1 else 0

theorem binary_zero (d e : Nat) (image : Array Fq) (c j : Nat) :
    (bin d e image c j).toNat = 0 := by unfold bin; dsimp only; split <;> rfl

theorem positive_zero (d n : Nat) (a : Nat → Array Fq) :
    packedProduct d n a (fun _ _ => 0) = 0 := by
  simp [packedProduct,Kron.sumNat_eq,Kron.packFast_eq]

end FinalRows
