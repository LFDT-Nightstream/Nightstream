import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Pair
import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Box
import Mathlib.Algebra.Order.BigOperators.Expect

/-! # Bounded constant-column witnesses on one fixed uniform support -/

namespace ProtogaLattice.Relations.ConstantColumnSIS
open Finset Matrix
open scoped Matrix BigOperators
local notation "F" => ZMod Params.v1Modulus

private def action {d r : ℕ} (x : Fin d → ℤ) : Matrix (Fin r) (Fin d) F →+ (Fin r → F) where
  toFun A := A *ᵥ (fun i => (x i : F))
  map_zero' := by simp
  map_add' _ _ := by simp [add_mulVec]

private theorem single_surjective {d r : ℕ} {x : Fin d → ℤ} (prim : Primitive x) :
    Function.Surjective (action (r := r) x) := by
  obtain ⟨a,ha⟩ := prim
  have eqn : ∑ i, (a i : F)*(x i : F) = 1 := by
    simpa only [Int.cast_sum,Int.cast_mul,Int.cast_one] using congrArg (Int.cast : ℤ → F) ha
  intro u
  refine ⟨fun k i => u k * (a i : F),funext fun k => ?_⟩
  change (∑ i, u k * (a i : F) * x i) = u k
  simp only [mul_assoc,← mul_sum,eqn,mul_one]

private theorem average_kernel {G H : Type} [AddGroup G] [AddGroup H] [Fintype G] [Fintype H]
    [DecidableEq H] (f : G →+ H) (surj : Function.Surjective f) :
    (𝔼 g, if f g = 0 then (1 : ℚ) else 0) = 1 / Fintype.card H := by
  classical
  have count := AddSubgroup.card_ker_mul_card_of_surjective surj
  rw [Fintype.expect_eq_sum_div_card,sum_boole]
  apply (div_eq_div_iff (by positivity) (by positivity)).mpr
  rw [one_mul]
  have eqn : Nat.card f.ker = (univ.filter fun g => f g = 0).card := by
    rw [Nat.card_eq_fintype_card,← Fintype.card_coe]
    exact Fintype.card_congr (Equiv.subtypeEquivRight fun g => by simp)
  rw [eqn,Nat.card_eq_fintype_card,Nat.card_eq_fintype_card] at count
  exact_mod_cast count

private def prob (r : ℕ) := 1 / (Params.v1Modulus : ℚ)^r
private def hit {d r : ℕ} (x : Fin d → ℤ) (A : Matrix (Fin r) (Fin d) F) : ℚ :=
  if action x A = 0 then 1 else 0

private theorem mean_hit {d r : ℕ} {x : Fin d → ℤ} (prim : Primitive x) :
    (𝔼 A, hit (r := r) x A) = prob r := by
  simpa only [hit,prob,Fintype.card_fun,Fintype.card_fin,ZMod.card,Nat.cast_pow] using
    average_kernel (action (r := r) x) (single_surjective prim)

private theorem mean_joint {d r : ℕ} {x y : Fin d → ℤ}
    (hx : x ∈ directions d Params.v1.chainMSIS) (hy : y ∈ directions d Params.v1.chainMSIS)
    (ne : x ≠ y) : (𝔼 A, hit (r := r) x A * hit y A) = (prob r)^2 := by
  classical
  obtain ⟨hx,sx⟩ := mem_filter.mp hx
  obtain ⟨hy,sy⟩ := mem_filter.mp hy
  obtain ⟨bx,a,pa⟩ := mem_filter.mp hx
  obtain ⟨by',b,pb⟩ := mem_filter.mp hy
  obtain ⟨i,j,det⟩ : ∃ i j, (x i : F)*y j-x j*y i ≠ 0 := by
    by_contra! all
    rcases primitive_chain_lines (box_mem.mp bx) (box_mem.mp by') a b pa pb all with h | h
    · exact ne h.symm
    · subst y; simp only [neg_neg] at sy; exact (lt_asymm sx sy)
  let f := pairAction (r := r) (fun i => (x i : F)) (fun i => (y i : F))
  have indicator (A) : hit x A * hit y A = if f A = 0 then 1 else 0 := by
    change (if action x A = 0 then (1 : ℚ) else 0) * (if action y A = 0 then 1 else 0) =
      if (action x A,action y A) = (0,0) then 1 else 0
    by_cases h : action x A = 0 <;> simp [h]
  simp_rw [indicator]
  rw [average_kernel f (pair_surjective _ _ i j det)]
  simp only [prob,Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,ZMod.card,Nat.cast_mul,Nat.cast_pow,pow_two,one_div,_root_.mul_inv_rev]

private theorem covariance {d r : ℕ} {x y : Fin d → ℤ}
    (hx : x ∈ directions d Params.v1.chainMSIS) (hy : y ∈ directions d Params.v1.chainMSIS) :
    (𝔼 A, (hit (r := r) x A-prob r)*(hit y A-prob r)) =
      if x=y then prob r*(1-prob r) else 0 := by
  classical
  have prim {z} (h : z ∈ directions d Params.v1.chainMSIS) : Primitive z :=
    (mem_filter.mp (mem_filter.mp h).1).2
  have expand (A : Matrix (Fin r) (Fin d) F) :
      (hit x A-prob r)*(hit y A-prob r) =
        hit x A*hit y A-hit x A*prob r-prob r*hit y A+prob r*prob r := by ring
  simp only [expand,expect_add_distrib,expect_sub_distrib,← expect_mul,← mul_expect,Fintype.expect_const,
    mean_hit (prim hx),mean_hit (prim hy)]
  by_cases same : x=y
  · subst y
    have idem (A : Matrix (Fin r) (Fin d) F) : hit x A * hit x A = hit x A := by unfold hit; split <;> norm_num
    simp only [idem,mean_hit (prim hx),ite_true]; ring
  · rw [ite_eq_right same,mean_joint hx hy same]; ring

open Classical in
noncomputable def misses {d r : ℕ} (A : Matrix (Fin r) (Fin d) F) : ℚ :=
  if ∀ x ∈ directions d Params.v1.chainMSIS, A *ᵥ (fun i => (x i : F)) ≠ 0 then 1 else 0

attribute [local irreducible] directions hit prob Params.v1Modulus in
theorem miss_moment (d r : ℕ) :
    let S := directions d Params.v1.chainMSIS
    (𝔼 A, misses (d := d) (r := r) A) * (S.card * prob r)^2 ≤ S.card * prob r * (1-prob r) := by
  classical
  let S := directions d Params.v1.chainMSIS
  have variance : (𝔼 A, (∑ x ∈ S, (hit (r := r) x A-prob r))^2) = S.card * prob r * (1-prob r) := by
    simp only [pow_two,sum_mul,mul_sum,expect_sum_comm]
    apply Eq.trans (sum_congr rfl fun x hx => sum_congr rfl fun y hy => covariance (r := r) (x := y) (y := x) hy hx)
    simp [mul_assoc,S]
  change _ ≤ S.card * prob r * (1-prob r)
  rw [expect_mul,← variance]
  apply expect_le_expect
  intro A _
  unfold misses
  split
  next h =>
    have zero (x) (hx : x ∈ S) : hit x A = 0 := by unfold hit; exact ite_eq_right (h x hx)
    rw [sum_congr rfl fun x hx => by rw [zero x hx,zero_sub],sum_const,nsmul_eq_mul]
    simp [S]
  next => simp only [zero_mul]; positivity

theorem chain_uniform_miss : (𝔼 A, misses (d := 2786) (r := 1088) A) < 1/131082 := by
  let μ : ℚ := (directions 2786 Params.v1.chainMSIS).card * prob 1088
  have qpos : 0 < (Params.v1Modulus : ℚ)^1088 := pow_pos (by exact_mod_cast Params.v1_prime.pos) _
  have lower : 131082 < μ := by
    change _ < _ * (1 / _)
    rw [mul_one_div,lt_div_iff₀ qpos]
    exact_mod_cast chain_many_directions
  have bill := miss_moment 2786 1088
  change _ * μ^2 ≤ μ*(1-prob 1088) at bill
  have p : 0 ≤ prob 1088 := (one_div_pos.mpr qpos).le
  have pos : 0 < μ := by linarith
  have bound := bill.trans (mul_le_of_le_one_right pos.le (by linarith : 1-prob 1088 ≤ 1))
  apply lt_of_le_of_lt _ (one_div_lt_one_div_of_lt (by norm_num : (0:ℚ)<131082) lower)
  apply (le_div_iff₀ pos).mpr
  exact le_of_mul_le_mul_right (by simpa only [pow_two,← mul_assoc,one_mul] using bound : _ ≤ 1*μ) pos

def HasWitness {d r : ℕ} (A : Matrix (Fin r) (Fin d) F) : Prop :=
  ∃ x : Fin d → ℤ, (∀ i, |x i| ≤ Params.v1.chainMSIS) ∧
    (fun i => (x i : F)) ≠ 0 ∧ A *ᵥ (fun i => (x i : F)) = 0

open Classical in
private theorem hasWitness_of_hit {r d : ℕ} (A : Matrix (Fin r) (Fin d) F) :
    1 - misses A ≤ if HasWitness A then (1 : ℚ) else 0 := by
  unfold misses
  split
  next => split <;> norm_num
  next h =>
    push Not at h
    obtain ⟨x,hx,kernel⟩ := h
    obtain ⟨bx,a,pa⟩ := mem_filter.mp (mem_filter.mp hx).1
    have nonzero : (fun i => (x i : F)) ≠ 0 := by
      intro zero
      have e (i) : (x i : F) = 0 := congrFun zero i
      have eqn := congrArg (Int.cast : ℤ → F) pa
      simp only [Int.cast_sum,Int.cast_mul,e,mul_zero,sum_const_zero,Int.cast_one] at eqn
      exact zero_ne_one eqn
    rw [ite_eq_left (show HasWitness A from ⟨x,box_mem.mp bx,nonzero,kernel⟩)]
    norm_num

open Classical in
theorem chain_uniform_existence :
    1 - 1/131082 < (𝔼 A : Matrix (Fin 1088) (Fin 2786) F, if HasWitness A then (1 : ℚ) else 0) := by
  have bound := expect_le_expect (s := univ) (fun A _ => hasWitness_of_hit (r := 1088) (d := 2786) A)
  rw [expect_sub_distrib,Fintype.expect_const] at bound
  linarith [chain_uniform_miss]

end ProtogaLattice.Relations.ConstantColumnSIS
