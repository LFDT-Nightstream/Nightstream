import tests.Whiteout.StepChart

/-! # Disintegration of the product Gaussian on a single moving line -/

namespace Whiteout.StepFactor
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`CoinCoset] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def offsets (r : Index → Fin 4) (n : ℕ) : Lifts :=
  fun i => if i.val < n then (r i).val else 0

private def actual (r : Index → Fin 4) (n : ℕ) (x : Space) : Lifts :=
  fun i => 4*x.1 i + offsets r n i

private theorem start_zero (r : Index → Fin 4) : offsets r 0 = 0 := by
  funext i
  simp [offsets]

private theorem offset_before (r : Index → Fin 4) (j : Index) :
    offsets r j.val j = 0 := ite_eq_right (lt_irrefl _)

private theorem offset_after (r : Index → Fin 4) (j : Index) :
    offsets r (j.val+1) j = (r j).val := ite_eq_left (Nat.lt_succ_self _)

private theorem away (r : Index → Fin 4) (j i : Index) (ne : i ≠ j) :
    offsets r (j.val+1) i = offsets r j.val i := by
  have d : i.val ≠ j.val := fun h => ne (Fin.ext h)
  dsimp [offsets]
  split <;> split <;> first | rfl | omega

private def factor (r : Lifts) (j : Index) (l : LineKey) : ℝ :=
  (∏ i : Fin 63, weight (1/16) 0 (r (j.succAbove i)) (l.1 i)) * ∏ i, kernel (l.2 i)

private theorem translated (v z : Payloads) (m : ℤ) :
    (∏ i, kernel (z i + m*v i)) =
    (∏ i, kernel (z i)) *
      Real.exp (-(slopeAt v z) * m - ((innerZ v v : ℝ)/25256^2) * (m:ℝ)^2 / 2) := by
  delta kernel slopeAt innerZ
  rw [← Real.exp_sum,← Real.exp_sum,← Real.exp_add]
  apply congrArg Real.exp
  push_cast
  simp only [Finset.sum_div,Finset.sum_mul,← Finset.sum_sub_distrib,← Finset.sum_add_distrib,
    ← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

private theorem combine (v z : Payloads) (i a : ℤ) :
    weight (1/16) 0 a i * (∏ k, kernel (z k + (4*i+a)*v k)) =
    (∏ k, kernel (z k)) * weight (curvature v) (slopeAt v z) a i := by
  rw [translated,mul_left_comm]
  congr 1
  delta curvature weight
  rw [← Real.exp_add]
  push_cast
  congr 1
  ring

private theorem split (v : Payloads) (j : Index) (r d : Lifts)
    (same : ∀ i, i ≠ j → r i = d i) (l : LineKey) (i : ℤ) :
    let x := (chart v j (r j)).symm (l,i)
    (∏ a, weight (1/16) 0 (r a) (x.1 a)) * (∏ a, kernel (x.2 a)) =
      factor d j l * weight (curvature v) (slopeAt v l.2) (r j) i := by
  dsimp only [chart,Equiv.coe_fn_symm_mk]
  rw [Fin.prod_univ_succAbove _ j,Fin.insertNth_apply_same]
  have rest : (∏ a : Fin 63, weight (1/16) 0 (r (j.succAbove a))
      (Fin.insertNth (α := fun _ => ℤ) j i l.1 (j.succAbove a))) =
      ∏ a : Fin 63, weight (1/16) 0 (d (j.succAbove a)) (l.1 a) := by
    apply Finset.prod_congr rfl
    intro a _
    rw [Fin.insertNth_apply_succAbove,same _ (j.succAbove_ne a)]
  rw [rest,mul_comm (weight _ _ _ _),mul_assoc,combine,factor,mul_assoc]

private theorem denominator (r : Index → Fin 4) (j : Index) :
    (∏ i, theta (offsets r (j.val+1) i)) * theta 0 =
    (∏ i, theta (offsets r j.val i)) * theta (r j).val := by
  rw [Fin.prod_univ_succAbove _ j,Fin.prod_univ_succAbove
    (fun i => theta (offsets r j.val i)) j,offset_after,offset_before,Int.cast_natCast,Int.cast_zero]
  have rest : (∏ a : Fin 63, theta (offsets r (j.val+1) (j.succAbove a))) =
      ∏ a : Fin 63, theta (offsets r j.val (j.succAbove a)) := by
    apply Finset.prod_congr rfl
    intro a _
    rw [away r j _ (j.succAbove_ne a)]
  rw [rest]
  ring

end
end Whiteout.StepFactor
