import Mathlib.Data.Nat.Size
import ProtogaLattice.Spec.Parameters.ModuleSISGame

/-! # Paper 2 integer witness encoding (formal-math, PaperDefs/Common/Encodings.lean) -/

namespace ProtogaLattice.Params.ModuleSISWire

def bit (b : Bool) : List Bool := if b then [true,false,false] else [false]

def records {α : Type} (xs : List α) (code : α → List Bool) : List Bool :=
  xs.flatMap (fun x => true :: code x) ++ [false]

def natural (n : ℕ) := records n.bits bit

def integer (z : ℤ) := true :: (bit (decide (z < 0)) ++ natural z.natAbs)

def indexed {n : ℕ} (f : Fin n → List Bool) :=
  records (List.finRange n) fun i => true :: (natural i.val ++ f i)

def witness {m d : ℕ} (z : Fin m → Fin d → ℤ) := indexed fun i => indexed fun j => integer (z i j)

theorem records_length {α : Type} (xs : List α) (f : α → List Bool) :
    (records xs f).length = (xs.map (fun x => (f x).length+1)).sum+1 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [records,List.flatMap_cons,List.length_append,List.length_cons,List.length_nil,List.map_cons,List.sum_cons] at ih ⊢
    omega

def naturalWidth (n : ℕ) := (n.bits.map fun b => if b then 4 else 2).sum+1

def integerWidth (z : ℤ) := (if z < 0 then 4 else 2) + naturalWidth z.natAbs

def indexedWidth {n : ℕ} (size : Fin n → ℕ) :=
  ((List.finRange n).map fun i => naturalWidth i.val + size i + 2).sum + 1

def witnessWidth {m d : ℕ} (z : Fin m → Fin d → ℤ) :=
  indexedWidth fun i => indexedWidth fun j => integerWidth (z i j)

theorem natural_exact (n : ℕ) : (natural n).length = naturalWidth n := by
  unfold natural naturalWidth
  rw [records_length]
  congr 2
  apply List.map_congr_left
  intro b _
  cases b <;> rfl

theorem integer_exact (z : ℤ) : (integer z).length = integerWidth z := by
  simp only [integer,List.length_cons,List.length_append,natural_exact,integerWidth]
  by_cases sign : z < 0 <;> simp [sign,bit] <;> omega

theorem indexed_exact {n : ℕ} (f : Fin n → List Bool) : (indexed f).length = indexedWidth fun i => (f i).length := by
  simp only [indexed,records_length,indexedWidth,List.length_cons,List.length_append,natural_exact]

theorem witness_exact {m d : ℕ} (z : Fin m → Fin d → ℤ) : (witness z).length = witnessWidth z := by
  simp only [witness,witnessWidth,indexed_exact,integer_exact]

private theorem bounded_records {α : Type} (xs : List α) (f : α → List Bool) (bound : ℕ)
    (fits : ∀ x, (f x).length ≤ bound) : (records xs f).length ≤ xs.length*(bound+1)+1 := by
  rw [records_length]
  apply Nat.succ_le_succ
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
    have h := fits x
    omega

theorem natural_length (n : ℕ) : (natural n).length ≤ 4*n.size+1 := by
  have h := bounded_records n.bits bit 3 (fun b => by cases b <;> decide)
  simpa only [natural,Nat.size_eq_bits_len,Nat.mul_comm] using h

theorem integer_length (z : ℤ) : (integer z).length ≤ 4*z.natAbs.size+5 := by
  have h := natural_length z.natAbs
  have b (x : Bool) : (bit x).length ≤ 3 := by cases x <;> decide
  have sign := b (decide (z < 0))
  simp only [integer,List.length_cons,List.length_append]
  omega

theorem indexed_length {n : ℕ} (f : Fin n → List Bool) (width bound : ℕ) (indices : n ≤ 2^width)
    (fits : ∀ i, (f i).length ≤ bound) : (indexed f).length ≤ n*(4*width+bound+3)+1 := by
  have h := bounded_records (List.finRange n) (fun i => true :: (natural i.val ++ f i)) (4*width+bound+2) (by
    intro i
    have hi := Nat.size_le.mpr (i.isLt.trans_le indices)
    have hn := natural_length i.val
    have hf := fits i
    simp only [List.length_cons,List.length_append]
    omega)
  simpa only [indexed,List.length_finRange] using h

def widthBound (magnitudeBits : ℕ) : ℕ :=
  2^19*(4*19+(64*(4*6+(4*magnitudeBits+5)+3)+1)+3)+1

theorem witness_length (z : ModuleSISGame.Witness) (b : ℕ) (fits : ∀ i j, (z i j).natAbs < 2^b) :
    (witness z).length ≤ widthBound b := by
  apply indexed_length _ 19 _ (by decide)
  intro i
  apply indexed_length _ 6 _ (by decide)
  intro j
  have h := Nat.size_le.mpr (fits i j)
  have h' := integer_length (z i j)
  omega

end ProtogaLattice.Params.ModuleSISWire
