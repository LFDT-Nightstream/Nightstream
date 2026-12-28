import tests.Whiteout.BoundFrame

/-! # Negacyclic multiplication in the high precision frame -/

namespace Whiteout.BoundProduct
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundRoots `Whiteout.BoundRoots
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundFrame `Whiteout.BoundFrame
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open AkitaFrequencyTable (Frequency Index)
open AkitaFrequencyProduct (Coordinates product)
open AkitaIntegerFrame ProtogaLattice.Math Finset
open AkitaFrequencyTable (mulRe mulIm)

-- ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyProduct.projection and discrepancy_row.
private def projected (s : Frequency) (i j : Index) : ℤ :=
  ∑ l : Index, negaSign 64 i j l * frame s l

private def spectralCell (s : Frequency) (i j : Index) : ℤ :=
  let a := root s.1 i
  let b := root s.1 j
  if s.2 then mulIm a b else mulRe a b

private def spectralImage (c v : Coordinates) (s : Frequency) : ℤ :=
  let a := applyMatrix frame c (s.1,false)
  let b := applyMatrix frame c (s.1,true)
  let u := applyMatrix frame v (s.1,false)
  let w := applyMatrix frame v (s.1,true)
  if s.2 then a*w+b*u else a*u-b*w

private theorem projection (s : Frequency) (i j : Index) :
    projected s i j = (if i.val+j.val<64 then 1 else -1) *
      frame s ⟨(i.val+j.val)%64,Nat.mod_lt _ (by decide)⟩ := by
  let t : Index := ⟨(i.val+j.val)%64,Nat.mod_lt _ (by decide)⟩
  have tv : t.val = if i.val+j.val<64 then i.val+j.val else i.val+j.val-64 := by
    dsimp [t]; split
    next h => exact Nat.mod_eq_of_lt h
    next h => rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]
  rw [projected,sum_eq_single t]
  · have sign : negaSign 64 i j t = (if i.val+j.val<64 then 1 else -1) := by
      unfold negaSign; rw [tv]; split_ifs <;> omega
    rw [sign]
  · intro l _ ne
    have h : l.val ≠ t.val := fun eqn => ne (Fin.ext eqn)
    rw [tv] at h
    have zero : negaSign 64 i j l = 0 := by unfold negaSign; split_ifs at * <;> omega
    rw [zero,zero_mul]
  · simp

private theorem cell_error (s : Frequency) (i j : Index) :
    |S*projected s i j - spectralCell s i j| ≤ 4*S := by
  rcases s with ⟨k,b⟩
  let w := 2*k.val+1
  have h := product_bounds (i.val*w) (j.val*w)
  rw [← Nat.add_mul] at h
  rw [projection]
  by_cases full : i.val+j.val<64
  · rw [ite_eq_left full, one_mul]
    cases b <;> simp only [frame,spectralCell,ite_true,Bool.false_eq_true,ite_false,
      Nat.mod_eq_of_lt full]
    · exact h.1
    · exact h.2.1
  · have cut : (i.val+j.val)%64+64 = i.val+j.val := by omega
    have count : (i.val+j.val)*w = (i.val+j.val)%64*w+64+k.val*128 := by
      conv_lhs => rw [← cut,Nat.add_mul]
      dsimp [w]; omega
    have shift : ((i.val+j.val)*w)%128 = ((i.val+j.val)%64*w+64)%128 := by
      rw [count]; simp
    rw [periodic shift,flipped] at h
    rw [ite_eq_right full,neg_one_mul]
    cases b <;> simp only [frame,spectralCell,ite_true,Bool.false_eq_true,ite_false]
    · exact h.1
    · exact h.2.1

private theorem projected_product (c v : Coordinates) (s : Frequency) :
    applyMatrix frame (product c v) s = ∑ i, ∑ j, c i * v j * projected s i j := by
  simp only [applyMatrix,product,projected,mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring

set_option maxRecDepth 4096 in
private theorem spectral_product (c v : Coordinates) (s : Frequency) :
    spectralImage c v s = ∑ i, ∑ j, c i*v j*spectralCell s i j := by
  rcases s with ⟨k,b⟩
  cases b <;> simp only [spectralImage,spectralCell,applyMatrix,frame,ite_false,ite_true,Bool.false_eq_true,
    mulRe,mulIm,sum_mul,mul_sum,mul_sub,mul_add,sum_sub_distrib,sum_add_distrib]
  all_goals
    congr 1 <;> rw [sum_comm] <;> apply sum_congr rfl <;> intro i _ <;> apply sum_congr rfl <;> intro j _ <;> ring

private def discrepancy (c v : Coordinates) (s : Frequency) := S*applyMatrix frame (product c v) s - spectralImage c v s

private theorem discrepancy_row (c v : Coordinates) (s : Frequency) :
    |discrepancy c v s| ≤ (4*S*(∑ i, |c i|)) * ∑ j, |v j| := by
  have distribute : discrepancy c v s = ∑ i, ∑ j, c i*v j*(S*projected s i j - spectralCell s i j) := by
    simp only [discrepancy,projected_product,spectral_product,mul_sum,mul_sub,sum_sub_distrib]
    congr 1
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [distribute]
  calc
    _ ≤ ∑ i, ∑ j, |c i*v j*(S*projected s i j-spectralCell s i j)| :=
      (abs_sum_le_sum_abs ..).trans (sum_le_sum fun _ _ => abs_sum_le_sum_abs ..)
    _ ≤ ∑ i, ∑ j, |c i| * |v j| * (4*S) := by
      simp only [abs_mul]
      exact sum_le_sum fun i _ => sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (cell_error s i j) (mul_nonneg (abs_nonneg _) (abs_nonneg _))
    _ = _ := by simp only [sum_mul,mul_sum]; rw [sum_comm]; exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

end Whiteout.BoundProduct
