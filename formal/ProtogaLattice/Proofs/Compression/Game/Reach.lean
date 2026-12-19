import ProtogaLattice.Proofs.Compression.Lib.Density
import ProtogaLattice.Spec.Compression.Game.Game

/-! # A strategy reaching a specified outcome within a draw and rejection budget -/

namespace ProtogaLattice.Compression.Game

open Finset Lib
open scoped BigOperators Classical
variable {α β : Type} {P : α → Prop} {R : β → Prop} {δ : ℝ} {n m k l : ℕ}

/-- For nonnegative δ, a certificate tracks at most n draws on each
retained path and charges at most k δ for excluded answers. These
answers may differ from the verifier's bad sets for soundness. -/
def Reach (δ : ℝ) : Game α → (α → Prop) → ℕ → ℕ → Prop
  | pure a, P, _, _ => P a
  | recv M next, P, n, k => ∃ msg : M, Reach δ (next msg) P n k
  | draw C _ next, P, n, k =>
    ∃ (skip : Finset C) (m l : ℕ), m < n ∧ l ≤ k ∧ density skip + l * δ ≤ k * δ ∧
      ∀ c, c ∉ skip → Reach δ (next c) P m l

namespace Reach

variable {g : Game α}

theorem widen (h : Reach δ g P n k) (pos : 0 ≤ δ) (draws : n ≤ m) (loss : k ≤ l) :
    Reach δ g P m l := by
  induction g with
  | pure a => exact h
  | recv M next ih =>
    obtain ⟨msg,ok⟩ := h
    exact ⟨msg,ih msg ok⟩
  | draw C bad next ih =>
    obtain ⟨skip,a,b,ha,hb,rate,ok⟩ := h
    exact ⟨skip,a,b,ha.trans_le draws,hb.trans loss,
      rate.trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr loss) pos),ok⟩

theorem mono (h : Reach δ g P n k) {S : α → Prop} (le : ∀ a, P a → S a) :
    Reach δ g S n k := by
  induction g generalizing n k with
  | pure a => exact le a h
  | recv M next ih =>
    obtain ⟨msg,ok⟩ := h
    exact ⟨msg,ih msg ok⟩
  | draw C bad next ih =>
    obtain ⟨skip,a,b,ha,hb,rate,ok⟩ := h
    exact ⟨skip,a,b,ha,hb,rate,fun c hc => ih c (ok c hc)⟩

theorem bind (h : Reach δ g P n k) (pos : 0 ≤ δ) (f : α → Game β)
    (each : ∀ a, P a → Reach δ (f a) R m l) :
    Reach δ (g.bind f) R (n+m) (k+l) := by
  induction g generalizing n k with
  | pure a => exact (each a h).widen pos (Nat.le_add_left _ _) (Nat.le_add_left _ _)
  | recv M next ih =>
    obtain ⟨msg,ok⟩ := h
    exact ⟨msg,ih msg ok⟩
  | draw C bad next ih =>
    obtain ⟨skip,a,b,ha,hb,rate,ok⟩ := h
    refine ⟨skip,a+m,b+l,Nat.add_lt_add_right ha _,Nat.add_le_add_right hb _,?_,
      fun c hc => ih c (ok c hc)⟩
    rw [Nat.cast_add,Nat.cast_add,add_mul,add_mul,← add_assoc]
    exact add_le_add_left rate _

theorem draw {C : Type} [Fintype C] [Nonempty C] {next : C → Game α} {bad : Finset C}
    (each : ∀ c, Reach δ (next c) P n k) :
    Reach δ (.draw C bad next) P (n+1) k :=
  ⟨∅,n,k,lt_add_one _,le_rfl,by rw [density_empty,zero_add],fun c _ => each c⟩

theorem except {C : Type} [Fintype C] [Nonempty C] {next : C → Game α} {bad : Finset C}
    (good : C → Prop) (rare : density (univ.filter (fun c => ¬ good c)) ≤ δ)
    (each : ∀ c, good c → Reach δ (next c) P n k) :
    Reach δ (.draw C bad next) P (n+1) (k+1) := by
  refine ⟨univ.filter (fun c => ¬ good c),n,k,lt_add_one _,Nat.le_succ _,?_,fun c hc => each c (by simpa using hc)⟩
  rw [Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm _ δ]
  exact add_le_add_left rare _

private def available (δ : ℝ) (P : α → Prop) (g : Game α) (k : ℕ) :=
  ∃ n, Reach δ g P n k

/-- Choose a message minimizing the rejection allowance over all
available draw counts. The game supplies any hard query limit. -/
noncomputable def select (δ : ℝ) (P : α → Prop) : Strategy α :=
  fun _ inst next =>
    if h : ∃ l, ∃ msg, available δ P (next msg) l then
      (Nat.find_spec h).choose
    else Classical.choice inst

theorem selected {M : Type} [Nonempty M] (next : M → Game α)
    (ok : ∃ msg, Reach δ (next msg) P n k) :
    ∃ m l, l ≤ k ∧ Reach δ (next (select δ P M next)) P m l := by
  have given : ∃ msg, available δ P (next msg) k := by
    obtain ⟨msg,h⟩ := ok
    exact ⟨msg,n,h⟩
  have h : ∃ l, ∃ msg, available δ P (next msg) l := ⟨k,given⟩
  unfold select
  rw [dite_eq_left h]
  obtain ⟨m,ok'⟩ := (Nat.find_spec h).choose_spec
  exact ⟨m,Nat.find h,Nat.find_min' h given,ok'⟩

theorem failure (h : Reach δ g P n k) (pos : 0 ≤ δ) :
    prob (select δ P) g (fun a => ¬ P a) ≤ k * δ := by
  induction g generalizing n k with
  | pure a =>
    change P a at h
    simp only [prob,ite_eq_right (not_not.mpr h)]
    positivity
  | recv M next ih =>
    obtain ⟨m,l,le,ok⟩ := selected next h
    exact (ih _ ok).trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr le) pos)
  | draw C bad next ih =>
    obtain ⟨skip,m,l,hm,hl,rate,ok⟩ := h
    refine le_trans ?_ rate
    rw [prob]
    have eq : (𝔼 c : C, if c ∈ skip then (1:ℝ) else 0) = density skip := by
      rw [Fintype.expect_eq_sum_div_card, sum_boole, show univ.filter (· ∈ skip) = skip by ext; simp]
      rfl
    rw [← eq, ← Fintype.expect_const (ι:=C) (l*δ),← expect_add_distrib]
    refine expect_le_expect fun c _ => ?_
    by_cases mem : c ∈ skip
    · rw [ite_eq_left mem]
      exact (prob_le_one ..).trans (le_add_of_nonneg_right (by positivity))
    · rw [ite_eq_right mem,zero_add]
      exact ih c (ok c mem)

end Reach

end ProtogaLattice.Compression.Game
