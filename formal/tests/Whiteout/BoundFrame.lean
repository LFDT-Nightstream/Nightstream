import tests.Whiteout.BoundRoots

/-! # Rounding at each frequency and across the integer frame -/

namespace Whiteout.BoundFrame
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingLift `Whiteout.BindingLift
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundRoots `Whiteout.BoundRoots
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset
open AkitaFrequencyTable (Frequency Index)
open AkitaIntegerFrame

private def root (k : Fin 32) (i : Index) := phase (i.val * (2*k.val+1))

private def frame (k : Frequency) (i : Index) :=
  if k.2 then (root k.1 i).2 else (root k.1 i).1

private theorem periodic {i j : ℕ} (h : i % 128 = j % 128) : phase i = phase j := by
  delta phase
  rw [h]

private theorem product_bounds (x y : ℕ) :
    |S*(phase (x+y)).1 - ((phase x).1*(phase y).1 - (phase x).2*(phase y).2)| ≤ 4*S ∧
    |S*(phase (x+y)).2 - ((phase x).1*(phase y).2 + (phase x).2*(phase y).1)| ≤ 4*S ∧
    |S*(phase (x%128+128-y%128)).1 -
      ((phase x).1*(phase y).1 + (phase x).2*(phase y).2)| ≤ 4*S := by
  have row := List.all_eq_true.mp checked (x%128) (List.mem_range.mpr (Nat.mod_lt _ (by decide)))
  have entry := List.all_eq_true.mp row (y%128) (List.mem_range.mpr (Nat.mod_lt _ (by decide)))
  rw [periodic (Nat.add_mod x y 128)]
  exact of_decide_eq_true entry

private theorem flipped (x : ℕ) : phase (x+64) = (-(phase x).1,-(phase x).2) := by
  rw [periodic (show (x+64)%128 = (x%128+64)%128 by omega)]
  conv => rhs; rw [periodic (show x%128 = x%128%128 by omega)]
  exact of_decide_eq_true (List.all_eq_true.mp opposite (x%128)
    (List.mem_range.mpr (Nat.mod_lt _ (by decide))))

private theorem relative (x y : ℕ) (h : y ≤ x) :
    |S*(phase (x-y)).1 - ((phase x).1*(phase y).1 + (phase x).2*(phase y).2)| ≤ 4*S := by
  rw [periodic (show (x-y)%128 = (x%128+128-y%128)%128 by omega)]
  exact (product_bounds x y).2.2

private theorem pair (k : Fin 32) (i j : Index) :
    |S*(phase (i.val.dist j.val * (2*k.val+1))).1 -
      ((root k i).1*(root k j).1 + (root k i).2*(root k j).2)| ≤ 4*S := by
  rcases le_total i.val j.val with h|h
  · rw [Nat.dist_eq_sub_of_le h, Nat.mul_sub_right_distrib, mul_comm (root k i).1,
      mul_comm (root k i).2]
    exact relative _ _ (Nat.mul_le_mul_right _ h)
  · rw [Nat.dist_comm,Nat.dist_eq_sub_of_le h,Nat.mul_sub_right_distrib]
    exact relative _ _ (Nat.mul_le_mul_right _ h)

private theorem close_cosine (x : ℕ) :
    |2^62 * (phase x).1 - S * cosine x| ≤ S-4*2^62 := by
  have h : cosine x = cosine (x%128) := by
    delta cosine
    simp only [Nat.and_two_pow_sub_one_eq_mod _ 7, show 2^7 = (128:ℕ) by decide, Nat.mod_mod]
  rw [h, periodic (show x%128 = x%128%128 by omega)]
  exact of_decide_eq_true (List.all_eq_true.mp near (x%128)
    (List.mem_range.mpr (Nat.mod_lt _ (by decide))))

private theorem comparison (k : Fin 32) (i j : Index) :
    |2^62 * ((root k i).1*(root k j).1 + (root k i).2*(root k j).2) -
      S^2 * cosine (i.val.dist j.val * (2*k.val+1))| ≤ S^2 := by
  have a := abs_le.mp (pair k i j)
  have b := abs_le.mp (close_cosine (i.val.dist j.val * (2*k.val+1)))
  rw [abs_le]
  unfold S at *
  constructor <;> linarith only [a.1,a.2,b.1,b.2]

private theorem sum_real (i j : Index) :
    ∑ k : Fin 32, S*(phase (i.val.dist j.val * (2*k.val+1))).1 =
      if i=j then 32*S^2 else 0 := by
  have hi : i.val.dist j.val < 64 := by unfold Nat.dist; omega
  have nums : List.ofFn (fun k : Fin 32 => k.val) = List.range 32 := by
    apply List.ext_getElem (by simp)
    intro n hn hm
    rw [List.getElem_ofFn,List.getElem_range]
  have h := of_decide_eq_true (List.all_eq_true.mp vanish _ (List.mem_range.mpr hi))
  rw [← nums,List.map_ofFn,List.sum_ofFn] at h
  simp only [Function.comp_apply] at h
  have dist : i.val.dist j.val = 0 ↔ i=j := by unfold Nat.dist; rw [Fin.ext_iff]; omega
  rw [← mul_sum,h,if_congr dist rfl rfl]
  split <;> ring

private theorem row_bound (i : Index) :
    ∑ j : Index, |gram frame i j - (if i=j then 32*S^2 else 0)| ≤ 8192*S := by
  calc
    _ ≤ ∑ _j : Index, ∑ _k : Fin 32, 4*S := by
      apply sum_le_sum
      intro j _
      rw [← sum_real,abs_sub_comm,gram,Fintype.sum_prod_type,← sum_sub_distrib]
      apply (abs_sum_le_sum_abs ..).trans
      apply sum_le_sum
      intro k _
      simp only [Fintype.sum_bool,frame,ite_true,Bool.false_eq_true,ite_false]
      rw [add_comm ((root k i).2 * _)]
      exact pair k i j
    _ = _ := by norm_num [Index,S]

end Whiteout.BoundFrame
