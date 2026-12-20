import ProtogaLattice.Proofs.Security.Oracle.AddressCharge

/-! # Acceptance-weighted retries of a parallel scalar challenge -/

namespace ProtogaLattice.RoK.Batch

open Finset
open scoped BigOperators Classical

abbrev Draw (r d : ℕ) := Fin r → Fin d

variable {r d m : ℕ} (P : Draw r d → Prop)

noncomputable def values (T : Fin m → Draw r d) (i : Fin r) :=
  (univ.filter fun j => P (T j)).image fun j => T j i

def Enough (T : Fin m → Draw r d) : Prop :=
  ∃ i, 7 < (values P T i).card

def Covered (T : Fin m → Draw r d) (x : Draw r d) : Prop :=
  ¬Enough P T ∧ ∀ i, x i ∈ values P T i

theorem rectangle (T : Fin m → Draw r d) :
    (univ.filter (Covered P T)).card ≤ 7^r := by
  let S := univ.filter (Covered P T)
  let f : S → ∀ i, ↥(values P T i) := fun x i => ⟨x.val i,(mem_filter.mp x.property).2.2 i⟩
  have inj : Function.Injective f := by
    intro x y same
    exact Subtype.ext (funext fun i => congrArg Subtype.val (congrFun same i))
  by_cases h : Enough P T
  · have empty : S = ∅ := filter_eq_empty_iff.mpr fun _ _ a => a.1 h
    change S.card ≤ _
    simp [empty]
  · have small (i : Fin r) : (values P T i).card ≤ 7 :=
      le_of_not_gt fun bad => h ⟨i,bad⟩
    have le := Fintype.card_le_of_injective f inj
    rw [Fintype.card_coe,Fintype.card_pi] at le
    refine le.trans ((prod_le_prod (g := fun _ => (7:ℕ))
      (fun i _ => by rw [Fintype.card_coe]; exact small i)).trans ?_)
    simp

variable (T : Fin (m+1) → Draw r d)

def Unique (j : Fin (m+1)) : Prop :=
  P (T j) ∧ ∃ i, ∀ k, P (T k) → T k i = T j i → k = j

theorem unique_count : (univ.filter (Unique P T)).card ≤ r*d := by
  let S := univ.filter (Unique P T)
  have pick (x : S) := (mem_filter.mp x.property).2.2
  let f (x : S) : Fin r × Fin d := (Classical.choose (pick x), T x.val (Classical.choose (pick x)))
  have inj : Function.Injective f := by
    intro x y same
    have fst : Classical.choose (pick x) = Classical.choose (pick y) := congrArg Prod.fst same
    have snd : T x.val (Classical.choose (pick x)) = T y.val (Classical.choose (pick y)) :=
      congrArg Prod.snd same
    rw [fst] at snd
    exact Subtype.ext (Classical.choose_spec (pick y) x.val (mem_filter.mp x.property).2.1 snd)
  simpa only [Fintype.card_coe,Fintype.card_prod,Fintype.card_fin] using Fintype.card_le_of_injective f inj

theorem unique_precomp (e : Equiv.Perm (Fin (m+1))) (j : Fin (m+1)) :
    Unique P (T ∘ e) j ↔ Unique P T (e j) := by
  refine and_congr_right fun _ => exists_congr fun i => ⟨fun h k hk eq => ?_,fun h k hk eq => ?_⟩
  · obtain ⟨k,rfl⟩ := e.surjective k
    exact congrArg e (h k hk eq)
  · exact e.injective (h (e k) hk eq)

theorem unique_mean [NeZero d] :
    (𝔼 U : Fin (m+1) → Draw r d, if Unique P U 0 then (1:ℝ) else 0) ≤
      (r:ℝ)*d/(m+1) := by
  let loss (U : Fin (m+1) → Draw r d) (j : Fin (m+1)) := if Unique P U j then (1:ℝ) else 0
  have eq (j : Fin (m+1)) : (𝔼 U, loss U 0) = 𝔼 U, loss U j := by
    let e := Equiv.swap j (0 : Fin (m+1))
    let flip := Equiv.arrowCongr e (Equiv.refl (Draw r d))
    refine Fintype.expect_equiv flip _ _ fun U => ?_
    change loss U 0 = loss (U ∘ e.symm) j
    simp [loss,unique_precomp,e]
  have total : (𝔼 U, ∑ j, loss U j) ≤ (r:ℝ)*d := by
    refine (expect_le_expect (g := fun _ => (r:ℝ)*d) (fun U _ => ?_)).trans_eq (Fintype.expect_const _)
    unfold loss
    rw [sum_boole]
    exact_mod_cast unique_count P U
  rwa [expect_sum_comm,show (∑ j, 𝔼 U, loss U j) = (m+1:ℝ)*(𝔼 U, loss U 0) by
    simp only [← eq,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_add,Nat.cast_one],
    mul_comm, ← le_div_iff₀ (by positivity : (0:ℝ) < m+1)] at total

theorem covered_or_unique (U : Fin m → Draw r d) (x : Draw r d) (hit : P x)
    (short : ¬Enough P U) : Covered P U x ∨ Unique P (Fin.cons x U) 0 := by
  by_cases covered : ∀ i, x i ∈ values P U i
  · exact Or.inl ⟨short,covered⟩
  push Not at covered
  obtain ⟨i,miss⟩ := covered
  right
  refine ⟨by simpa using hit,i,fun j => ?_⟩
  cases j using Fin.cases with
  | zero => exact fun _ _ => rfl
  | succ j =>
    simp only [Fin.cons_succ,Fin.cons_zero]
    exact fun hj eq => False.elim (miss (mem_image.mpr ⟨j,mem_filter.mpr ⟨mem_univ _,hj⟩,eq⟩))

noncomputable def retryLoss (r d m : ℕ) : ℝ := (7:ℝ)^r/d^r + (r:ℝ)*d/(m+1)

theorem retry [NeZero d] :
    (𝔼 x, 𝔼 U : Fin m → Draw r d, if P x ∧ ¬Enough P U then (1:ℝ) else 0) ≤
      retryLoss r d m := by
  let step (x : Draw r d) (U : Fin m → Draw r d) :=
    if Unique P (Fin.cons x U) 0 then (1:ℝ) else 0
  have solo : (𝔼 x, 𝔼 U, step x U) ≤ (r:ℝ)*d/(m+1) := by
    have eq := Fintype.expect_equiv (Fin.consEquiv (fun _ : Fin (m+1) => Draw r d))
      (fun t => step t.1 t.2) (fun U => if Unique P U 0 then (1:ℝ) else 0) (fun _ => rfl)
    rw [← univ_product_univ,expect_product] at eq
    exact eq.trans_le (unique_mean P)
  have seen : (𝔼 x, 𝔼 U : Fin m → Draw r d, if Covered P U x then (1:ℝ) else 0) ≤
      (7:ℝ)^r/d^r := by
    rw [expect_comm]
    refine le_trans (expect_le_expect (g := fun _ => (7:ℝ)^r/d^r) fun U _ => ?_)
      (Fintype.expect_const _).le
    rw [Fintype.expect_eq_sum_div_card,sum_boole,Fintype.card_fun,Fintype.card_fin,Fintype.card_fin,
      Nat.cast_pow]
    exact div_le_div_of_nonneg_right (by exact_mod_cast rectangle P U) (by positivity)
  refine le_trans ?_ (add_le_add seen solo)
  rw [← expect_add_distrib]
  refine expect_le_expect fun x _ => ?_
  rw [← expect_add_distrib]
  refine expect_le_expect fun U _ => ?_
  unfold step
  by_cases h : P x ∧ ¬Enough P U
  · rcases covered_or_unique P U x h.1 h.2 with left | right
    · simp only [ite_eq_left left]; split_ifs <;> norm_num
    · simp only [ite_eq_left right]; split_ifs <;> norm_num
  · simp only [ite_eq_right h]; split_ifs <;> norm_num

end ProtogaLattice.RoK.Batch
