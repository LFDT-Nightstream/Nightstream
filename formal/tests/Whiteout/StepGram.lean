import tests.Whiteout.StepFactor
import tests.Whiteout.StepSpin

/-! # The stored Gram row and the incremental numerator of the fused passes -/

namespace Whiteout.StepGram
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`StepSpin] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def gram (s : Payloads) (j : Index) : ℤ :=
  if _h : j.val < 32 then innerZ s (rot s j)
  else if j.val = 32 then 0
  else -innerZ s (rot s ⟨64-j.val,by omega⟩)

private theorem gram_eq (s : Payloads) (j : Index) :
    gram s j = innerZ s (rot s j) := by
  unfold gram
  split
  · rfl
  · split
    · next h =>
      have eq : j = 32 := Fin.ext h
      subst j
      exact (dot_half s).symm
    · have e : innerZ s (rot s ⟨64-j.val,by omega⟩) = -innerZ s (rot s j) :=
        dot_reflect s j (by omega)
      rw [e,neg_neg]

private theorem gram_zero (s : Payloads) : gram s 0 = innerZ s s := by
  rw [gram_eq,rot_zero]

private theorem lag (s : Payloads) (i j : Index) (h : i ≤ j) :
    innerZ (rot s i) (rot s j) = gram s ⟨j.val-i.val,by omega⟩ := by
  rw [gram_eq]
  exact dot_rot s i j h

private theorem diagonal (s : Payloads) (j : Index) :
    innerZ (rot s j) (rot s j) = innerZ s s := by
  rw [lag s j j le_rfl,show (⟨j.val-j.val,by omega⟩ : Index) = 0 by simp,gram_zero]

private structure Witness where
  s : Payloads
  digits : ∀ a, |s a| ≤ 127
  small : 16 * innerZ s s ≤ 25256^2

private theorem allowed (w : Witness) (j : Index) :
    16 * innerZ (rot w.s j) (rot w.s j) ≤ 25256^2 := by
  rw [diagonal]
  exact w.small

private def shifted (s z : Payloads) (t : Lifts) : Payloads :=
  fun a => z a + ∑ j, t j * rot s j a

private def mask (s : Payloads) (x : Space) := shifted s x.2 (-x.1)

private theorem shifted_update (s z : Payloads) (t : Lifts) (j : Index) (a : ℤ) (zero : t j = 0) :
    shifted s z (Function.update t j a) = fun i => shifted s z t i + a * rot s j i := by
  funext i
  unfold shifted
  rw [Fin.sum_univ_succAbove _ j,Fin.sum_univ_succAbove (fun k => t k * rot s k i) j]
  simp only [Function.update_self,Function.update_of_ne (j.succAbove_ne _),zero,zero_mul,zero_add]
  ring

private def dots (s z : Payloads) : Lifts := fun j => innerZ z (rot s j)
private def lagged (s : Payloads) (j i : Index) : ℤ :=
  gram s ⟨j.val-i.val,by omega⟩
private def before (s : Payloads) (d t : Lifts) (j : Index) : ℤ :=
  d j + ∑ i ∈ Finset.univ.filter (fun i : Index => i < j), t i * lagged s j i
private def fused (s : Payloads) (d c t : Lifts) (j : Index) : ℤ :=
  c j * 25256^2 + 16 * before s d t j

private theorem correlation (s z : Payloads) (t : Lifts) (j : Index)
    (zero : ∀ i, j ≤ i → t i = 0) :
    innerZ (shifted s z t) (rot s j) = before s (dots s z) t j := by
  unfold before dots
  change (∑ a, (z a + ∑ i, t i * rot s i a) * rot s j a) = _
  simp only [add_mul,Finset.sum_add_distrib,Finset.sum_mul]
  refine congrArg (fun a : ℤ => innerZ z (rot s j) + a) ?_
  rw [Finset.sum_comm,Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro i _
  split
  · next h =>
    have e := lag s i j (le_of_lt h)
    rw [show lagged s j i = innerZ (rot s i) (rot s j) from e.symm]
    delta innerZ
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => mul_assoc _ _ _
  · next h => simp only [zero i (le_of_not_gt h),zero_mul,Finset.sum_const_zero]

private theorem linear_input (s z : Payloads) (c t : Lifts) (j : Index)
    (zero : ∀ i, j ≤ i → t i = 0) :
    numerator (rot s j) j (c,shifted s z t) = fused s (dots s z) (fun i => 4*c i) t j := by
  delta numerator fused
  rw [correlation _ _ _ _ zero]

end
end Whiteout.StepGram
