import ProtogaLattice.Proofs.Compiler.Field.Machine
import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader

/-!
# Canonical binary field words and their fixed-width little-endian bit representation
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldBits

open CellReader (Byte digits)
open CompilerAig (ascii)

def fixed (n k : ℕ) : List Byte := List.ofFn fun i : Fin k => ascii (n.testBit i.val)

theorem fixed_succ (n k : ℕ) :
    fixed n (k+1) = ascii (n.testBit 0) :: fixed (n/2) k := by
  rw [fixed,List.ofFn_succ]
  simp only [Fin.val_zero,Fin.val_succ,Nat.testBit_succ,fixed]

theorem fixed_zero (k : ℕ) : fixed 0 k = List.replicate k 48 := by
  simp only [fixed,Nat.zero_testBit,ascii,Bool.false_eq_true,ite_false,List.ofFn_const]

theorem digit_succ (n : ℕ) (h : 2 ≤ n) :
    digits n = digits (n/2) ++ [ascii (n.testBit 0)] := by
  unfold digits
  rw [Nat.toDigits_of_base_le (by decide) h,List.map_append]
  congr 1
  have := Nat.mod_lt n (by decide : 0<2)
  rcases (show n%2=0 ∨ n%2=1 by omega) with hn | hn <;> simp [Nat.testBit_zero,hn,ascii] <;> rfl

theorem fixed_digits (n k : ℕ) (positive : 0<k) (fit : n<2^k) :
    fixed n k = (digits n).reverse ++ List.replicate (k-(digits n).length) 48 := by
  induction k generalizing n with
  | zero => omega
  | succ k ih =>
    rw [fixed_succ]
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> rw [fixed_zero] <;> rfl
    · have kp : 0 < k := by cases k <;> simp_all; omega
      have fit' : n/2 < 2^k := by rw [Nat.pow_succ] at fit; omega
      rw [ih (n/2) kp fit',digit_succ n large]
      simp [List.reverse_append]

theorem digits_first (n : ℕ) (hn : 0<n) : ∃ tail, digits n = 49::tail := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    by_cases h : n<2
    · interval_cases n
      exact ⟨[],rfl⟩
    · have smaller := Nat.div_lt_self hn (by decide : 1<2)
      have pos : 0<n/2 := by omega
      obtain ⟨tail,eq⟩ := ih _ smaller pos
      rw [digit_succ n (by omega),eq]
      exact ⟨_,rfl⟩

theorem packed_eq (x : F) :
    FieldMachine.packed x = (digits x.val).reverse ++ List.replicate (64-(digits x.val).length) 48 :=
  fixed_digits x.val 64 (by decide) (FieldCircuit.field_width x)

theorem digits_size (x : F) : (digits x.val).length ≤ 64 := by
  simp only [digits,List.length_map]
  exact (Nat.length_toDigits_le_iff (by decide : 1<2) (by decide : 0<64)).mpr (FieldCircuit.field_width x)

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldBits
