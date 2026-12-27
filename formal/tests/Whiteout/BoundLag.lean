import tests.Whiteout.BindingLift
import Mathlib.Data.Nat.Dist

/-! # The autocorrelation check bounds the energy at each odd frequency -/

namespace Whiteout.BoundLag
open Finset

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingLift `Whiteout.BindingLift
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem upper_triangle {d : ℕ} (f : Fin (d+1) → Fin (d+1) → ℤ) :
    (∑ m : Fin d, ∑ i : Fin (d+1-m.succ.val),
        f ⟨i.val,by omega⟩ ⟨i.val + m.succ.val,by omega⟩) =
      ∑ i, ∑ j, if i < j then f i j else 0 := by
  rw [← Fintype.sum_sigma',← Fintype.sum_prod_type',← sum_filter]
  refine sum_bij (fun p _ =>
    (⟨p.snd.val,by omega⟩,⟨p.snd.val + p.fst.succ.val,by omega⟩)) ?_ ?_ ?_ ?_
  · intro p _
    refine mem_filter.mpr ⟨mem_univ _,?_⟩
    exact Fin.mk_lt_mk.mpr (Nat.lt_add_of_pos_right (Nat.succ_pos _))
  · rintro ⟨m,i⟩ _ ⟨n,j⟩ _ h
    obtain ⟨h₁,h₂⟩ := Prod.mk.inj h
    simp only [Fin.mk.injEq,Fin.val_succ] at h₁ h₂
    have : m = n := by omega
    subst n
    have : i = j := by omega
    subst j
    rfl
  · rintro ⟨i,j⟩ h
    have hij : i < j := (mem_filter.mp h).2
    let m : Fin d := ⟨j.val - i.val - 1,by omega⟩
    refine ⟨⟨m,⟨i.val,by dsimp [m]; omega⟩⟩,mem_univ _,Prod.ext rfl ?_⟩
    exact Fin.ext (by dsimp [m]; omega)
  · exact fun _ _ => rfl

private theorem symmetric_sum (f : Fin 64 → Fin 64 → ℤ) (symm : ∀ i j, f i j = f j i) :
    (∑ i, ∑ j, f i j) = (∑ i, f i i) + 2 * ∑ i, ∑ j, if i < j then f i j else 0 := by
  have split (i j : Fin 64) : f i j = (if i = j then f i j else 0) +
      ((if i < j then f i j else 0) + (if j < i then f j i else 0)) := by
    rcases lt_trichotomy i j with h | rfl | h
    · simp [h,h.ne,h.not_gt]
    · simp
    · simp [h,h.ne',h.not_gt,symm i j]
  calc
    _ = ∑ i, ∑ j, ((if i = j then f i j else 0) +
        ((if i < j then f i j else 0) + (if j < i then f j i else 0))) :=
      sum_congr rfl fun i _ => sum_congr rfl fun j _ => split i j
    _ = _ := by
      simp only [sum_add_distrib,sum_ite_eq,mem_univ,ite_true,two_mul]
      exact congrArg (_ + ·) (congrArg (_ + ·) (sum_comm))

private theorem lag_eq (c : Fin 64 → ℤ) (e : Fin 32) :
    value (autocorrelation c) e =
      ∑ i : Fin 64, ∑ j : Fin 64, cosine (i.val.dist j.val * (2*e.val+1)) * c i * c j := by
  have symm (i j : Fin 64) :
      cosine (i.val.dist j.val * (2*e.val+1)) * c i * c j =
        cosine (j.val.dist i.val * (2*e.val+1)) * c j * c i := by
    rw [Nat.dist_comm,mul_right_comm]
  rw [symmetric_sum _ symm,← upper_triangle (d := 63)]
  change (∑ i : Fin 64, c i * c i) * 2^62 +
    (∑ m : Fin 63, 2 * ((∑ i : Fin (64-m.succ.val),
      c ⟨i.val,by omega⟩ * c ⟨i.val + m.succ.val,by omega⟩) *
        cosine (m.succ.val * (2*e.val+1)))) = _
  congr 1
  · rw [sum_mul]
    refine sum_congr rfl fun i _ => ?_
    rw [Nat.dist_self,zero_mul,show cosine 0 = 2^62 by decide,mul_assoc (2^62 : ℤ),mul_comm]
  · rw [mul_sum]
    refine sum_congr rfl fun m _ => ?_
    rw [sum_mul]
    refine congrArg (2 * ·) (sum_congr rfl fun i _ => ?_)
    rw [Nat.dist_eq_sub_of_le (Nat.le_add_right _ _),Nat.add_sub_cancel_left,
      mul_assoc (cosine _),mul_comm]

private theorem energy (c u v : Fin 64 → ℤ) (e : Fin 32)
    (h : ∀ i j : Fin 64, |2^62 * (u i * u j + v i * v j) -
      ((2:ℤ)^96)^2 * cosine (i.val.dist j.val * (2*e.val+1))| ≤ ((2:ℤ)^96)^2)
    (hc : ∀ i, |c i| ≤ 31)
    (ok : value (autocorrelation c) e ≤ 192^2 * 2^62 - 2^23) :
    2^62 * ((∑ i, u i * c i)^2 + (∑ i, v i * c i)^2) ≤
      (192^2 * 2^62 - 2^22) * ((2:ℤ)^96)^2 := by
  let D := ((2:ℤ)^96)^2
  let err (i j : Fin 64) := 2^62 * (u i * u j + v i * v j) -
    D * cosine (i.val.dist j.val * (2*e.val+1))
  have single (i j : Fin 64) : err i j * c i * c j ≤ D * 31 * 31 := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul,abs_mul]
    exact mul_le_mul (mul_le_mul (h i j) (hc i) (abs_nonneg _) (by decide))
      (hc j) (abs_nonneg _) (by decide)
  have total : 2^62 * ((∑ i, u i * c i)^2 + (∑ i, v i * c i)^2) -
      D * value (autocorrelation c) e ≤ 64 * (64 * (D * 31 * 31)) := by
    calc
      _ = ∑ i, ∑ j, err i j * c i * c j := by
        rw [lag_eq,pow_two (∑ i, u i * c i),pow_two (∑ i, v i * c i)]
        rw [sum_mul_sum,sum_mul_sum]
        simp only [← sum_add_distrib,mul_sum,← sum_sub_distrib]
        refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
        unfold err
        ring
      _ ≤ ∑ _i : Fin 64, ∑ _j : Fin 64, D * 31 * 31 :=
        sum_le_sum fun i _ => sum_le_sum fun j _ => single i j
      _ = _ := by simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_ofNat]
  have limit := Int.mul_le_mul_of_nonneg_left ok (show 0 ≤ D by decide)
  unfold D at total limit
  omega

end Whiteout.BoundLag
