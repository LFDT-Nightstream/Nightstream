import ProtogaLattice.Implementation.Compression.Akita.Frequency.Table
import ProtogaLattice.Foundations.Ring.Nega.Ring

/-!
# Squared-norm bound from the terminal Akita frequency measurements
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyProduct

open AkitaFrequencyTable AkitaIntegerFrame AkitaRecursiveNorm ProtogaLattice.Math Finset

abbrev Coordinates := Index → ℤ

def product (c v : Coordinates) (l : Index) : ℤ :=
  ∑ i, ∑ j, c i * v j * negaSign 64 i j l

def projected (s : Frequency) (i j : Index) : ℤ :=
  ∑ l : Index, negaSign 64 i j l * frame s l

def spectralCell (s : Frequency) (i j : Index) : ℤ :=
  let a := atRoot (table 64).roots s.1.val i.val
  let b := atRoot (table 64).roots s.1.val j.val
  if s.2 then mulIm a b else mulRe a b

def spectralImage (c v : Coordinates) (s : Frequency) : ℤ :=
  let a := applyMatrix frame c (s.1,false)
  let b := applyMatrix frame c (s.1,true)
  let u := applyMatrix frame v (s.1,false)
  let w := applyMatrix frame v (s.1,true)
  if s.2 then a*w+b*u else a*u-b*w

theorem projection (s : Frequency) (i j : Index) :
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

theorem cell_error (cert : CellBound) (s : Frequency) (i j : Index) :
    |P*projected s i j - spectralCell s i j| ≤ 6*P := by
  have cert := of_decide_eq_true (frame_residual cert s.1 i j)
  rw [projection]
  rcases s with ⟨k,b⟩
  cases b <;> simp only [frame,spectralCell,Bool.false_eq_true,ite_false,ite_true ]
  all_goals
    split_ifs at * <;> simp_all

theorem projected_product (c v : Coordinates) (s : Frequency) :
    applyMatrix frame (product c v) s = ∑ i, ∑ j, c i * v j * projected s i j := by
  simp only [applyMatrix,product,projected,mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring

theorem spectral_product (c v : Coordinates) (s : Frequency) :
    spectralImage c v s = ∑ i, ∑ j, c i*v j*spectralCell s i j := by
  rcases s with ⟨k,b⟩
  cases b <;> simp only [spectralImage,spectralCell,applyMatrix,frame,ite_false,ite_true,Bool.false_eq_true,
    mulRe,mulIm,sum_mul,mul_sum,mul_sub,mul_add,sum_sub_distrib,sum_add_distrib]
  all_goals
    congr 1 <;> rw [sum_comm] <;> apply sum_congr rfl <;> intro i _ <;> apply sum_congr rfl <;> intro j _ <;> ring

def discrepancy (c v : Coordinates) (s : Frequency) := P*applyMatrix frame (product c v) s - spectralImage c v s

theorem discrepancy_row (cert : CellBound) (c v : Coordinates) (s : Frequency) :
    |discrepancy c v s| ≤ (6*P*(∑ i, |c i|)) * ∑ j, |v j| := by
  have distribute : discrepancy c v s = ∑ i, ∑ j, c i*v j*(P*projected s i j - spectralCell s i j) := by
    simp only [discrepancy,projected_product,spectral_product,mul_sum,mul_sub,sum_sub_distrib]
    congr 1
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [distribute]
  calc
    _ ≤ ∑ i, ∑ j, |c i*v j*(P*projected s i j-spectralCell s i j)| :=
      (abs_sum_le_sum_abs ..).trans (sum_le_sum fun _ _ => abs_sum_le_sum_abs ..)
    _ ≤ ∑ i, ∑ j, |c i| * |v j| * (6*P) := by
      simp only [abs_mul]
      exact sum_le_sum fun i _ => sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (cell_error cert s i j) (mul_nonneg (abs_nonneg _) (abs_nonneg _))
    _ = _ := by simp only [sum_mul,mul_sum]; rw [sum_comm]; exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

theorem spectral_power (c v : Coordinates) (h : ∀ k : Fin 32,
    (applyMatrix frame c (k,false))^2 + (applyMatrix frame c (k,true))^2 ≤ 18^2*P^2) :
    power (spectralImage c v) ≤ 18^2*P^2*power (applyMatrix frame v) := by
  rw [power,power,Fintype.sum_prod_type,Fintype.sum_prod_type,mul_sum]
  apply sum_le_sum
  intro k _
  simp only [Fintype.sum_bool,spectralImage,ite_true,Bool.false_eq_true,ite_false]
  calc
    _ = ((applyMatrix frame c (k,false))^2 + (applyMatrix frame c (k,true))^2) *
        ((applyMatrix frame v (k,true))^2 + (applyMatrix frame v (k,false))^2) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (h k) (by positivity)

theorem product_power (gram : GramBound) (cells : CellBound) (c v : Coordinates) (mass : ∑ i, |c i| ≤ 53) (h : ∀ k : Fin 32,
    (applyMatrix frame c (k,false))^2 + (applyMatrix frame c (k,true))^2 ≤ 18^2*P^2) :
    power (product c v) ≤ 20^2*power v := by
  have bounds (x : Coordinates) := frame_bounds frame (32*P^2) (P^2) x (frame_error gram)
  have small : power (discrepancy c v) ≤ P^4*power v := by
    refine (error_energy _ v (6*P*53) (fun i => (discrepancy_row cells c v i).trans ?_)).trans ?_
    · gcongr
    · apply mul_le_mul_of_nonneg_right _ (sum_nonneg fun _ _ => sq_nonneg _)
      norm_num [Frequency,Index,P]
  apply filtered_bound frame P (by decide) v (product c v) (spectralImage c v) (discrepancy c v)
  · simpa only [show (32:ℤ)*P^2-P^2=31*P^2 by ring] using (bounds _).1
  · simpa only [show (32:ℤ)*P^2+P^2=33*P^2 by ring] using (bounds _).2
  · exact spectral_power _ _ h
  · exact small
  · intro i; simp [discrepancy]

end ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyProduct
