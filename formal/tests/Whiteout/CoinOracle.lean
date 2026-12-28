import tests.Whiteout.OracleTree
import tests.Whiteout.LawNonce

/-! # Fresh replies at adaptively selected oracle addresses -/

namespace Whiteout.CoinOracle
open ProtogaLattice.RoK Whiteout.Forking Whiteout.Privacy
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LawNonce `Whiteout.LawNonce
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {K A V : Type} [DecidableEq K]
    (t : OracleComp K A V) (addr : V → K)

private theorem unchanged (ω : K → A) (k : K) (a : A) (fresh : k ∉ visited t ω) :
    t.run (Function.update ω k a) = t.run ω := by
  induction t with
  | pure => rfl
  | query i next ih =>
    rw [visited_query, Finset.mem_insert, not_or] at fresh
    change (next (Function.update ω k a i)).run (Function.update ω k a) = (next (ω i)).run ω
    rw [Function.update_of_ne (Ne.symm fresh.1)]
    exact ih _ fresh.2

private def exchange (p : (K → A) × A) : (K → A) × A :=
  let k := addr (t.run p.1)
  if k ∈ visited t p.1 then p else (Function.update p.1 k p.2, p.1 k)

private theorem exchange_twice : Function.Involutive (exchange t addr) := by
  rintro ⟨ω,a⟩
  by_cases h : addr (t.run ω) ∈ visited t ω
  · have fixed : exchange t addr (ω,a) = (ω,a) := ite_eq_left h
    rw [fixed, fixed]
  · have move : exchange t addr (ω,a) =
        (Function.update ω (addr (t.run ω)) a, ω (addr (t.run ω))) := ite_eq_right h
    rw [move]
    dsimp only [exchange]
    rw [unchanged t ω _ a h, ite_eq_right (mt (stable t ω _ a).mp h),
      Function.update_idem, Function.update_eq_self, Function.update_self]

private theorem average_error {X : Type} [Fintype X] {f g e : X → ℝ}
    (h : ∀ x, |f x - g x| ≤ e x) : |average f - average g| ≤ average e := by
  unfold average
  rw [← sub_div, abs_div, abs_of_nonneg (Nat.cast_nonneg (Fintype.card X) : (0 : ℝ) ≤ _),
    ← Finset.sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun x _ => h x)) (Nat.cast_nonneg _)

private theorem average_fixed {X : Type} [Fintype X] [Nonempty X] (r : ℝ) :
    average (fun _ : X => r) = r := by
  rw [average, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (by positivity)]

variable [Fintype K] [Fintype A] [Nonempty A] (f : V → A → (K → A) → ℝ)

private theorem consistent :
    average (fun ω => f (t.run ω) (ω (addr (t.run ω))) ω) =
    average (fun ω => average fun a =>
      if addr (t.run ω) ∈ visited t ω then f (t.run ω) (ω (addr (t.run ω))) ω
      else f (t.run ω) a (Function.update ω (addr (t.run ω)) a)) := by
  let g := fun p : (K → A) × A => f (t.run p.1) (p.1 (addr (t.run p.1))) p.1
  let swap := Function.Involutive.toPerm _ (exchange_twice t addr)
  have invariant : average g = average (fun p => g (exchange t addr p)) := by
    unfold average
    exact congrArg (fun r : ℝ => r / Fintype.card ((K → A) × A)) (Equiv.sum_comp swap g).symm
  rw [split_average, split_average] at invariant
  have first : (fun ω : K → A => average fun a => g (ω,a)) =
      (fun ω => f (t.run ω) (ω (addr (t.run ω))) ω) := by
    funext ω
    exact average_fixed (X := A) (f (t.run ω) (ω (addr (t.run ω))) ω)
  rw [first] at invariant
  refine invariant.trans ?_
  apply congrArg average
  funext ω
  apply congrArg average
  funext a
  by_cases h : addr (t.run ω) ∈ visited t ω
  · rw [ite_eq_left h]
    exact congrArg g (show exchange t addr (ω,a) = (ω,a) from ite_eq_left h)
  · rw [ite_eq_right h]
    have move : exchange t addr (ω,a) =
        (Function.update ω (addr (t.run ω)) a, ω (addr (t.run ω))) := ite_eq_right h
    rw [move]
    dsimp only [g]
    rw [unchanged t ω _ a h, Function.update_self]

private theorem fresh (unused : ∀ ω, addr (t.run ω) ∉ visited t ω) :
    average (fun ω => f (t.run ω) (ω (addr (t.run ω))) ω) =
    average (fun ω => average fun a => f (t.run ω) a (Function.update ω (addr (t.run ω)) a)) := by
  rw [consistent]
  apply congrArg average
  funext ω
  apply congrArg average
  funext a
  exact ite_eq_right (unused ω)

private theorem resampling (hf : ∀ v a ω, 0 ≤ f v a ω ∧ f v a ω ≤ 1) :
    |average (fun ω => f (t.run ω) (ω (addr (t.run ω))) ω) -
      average (fun ω => average fun a =>
        f (t.run ω) a (Function.update ω (addr (t.run ω)) a))| ≤
      average (fun ω => if addr (t.run ω) ∈ visited t ω then (1 : ℝ) else 0) := by
  rw [consistent]
  apply average_error
  intro ω
  rw [← average_fixed (X := A) (if addr (t.run ω) ∈ visited t ω then (1 : ℝ) else 0)]
  apply average_error
  intro a
  split
  · exact abs_sub_le_iff.mpr
      ⟨(sub_le_self _ (hf _ _ _).1).trans (hf _ _ _).2,
       (sub_le_self _ (hf _ _ _).1).trans (hf _ _ _).2⟩
  · rw [sub_self, abs_zero]


private theorem transpose {X Y : Type} [Fintype X] [Fintype Y] (f : X → Y → ℝ) :
    average (fun x => average (f x)) = average (fun y => average fun x => f x y) := by
  unfold average
  rw [← Finset.sum_div, ← Finset.sum_div, Finset.sum_comm]
  ring

private theorem nonce {N : Type} [Fintype N] (select : N → V → K)
    (injective : ∀ v, Function.Injective (fun n => select n v)) {q : ℕ}
    (limit : t.QueryBound q) (observe : N → V → A → (K → A) → ℝ)
    (test : ∀ n v a ω, 0 ≤ observe n v a ω ∧ observe n v a ω ≤ 1) :
    |average (fun n => average fun ω =>
        observe n (t.run ω) (ω (select n (t.run ω))) ω) -
      average (fun n => average fun ω => average fun a =>
        observe n (t.run ω) a (Function.update ω (select n (t.run ω)) a))| ≤
        (q : ℝ) / Fintype.card N := by
  refine (average_error fun n => resampling t (select n) (observe n) (test n)).trans ?_
  rw [transpose (fun n ω => if select n (t.run ω) ∈ visited t ω then (1 : ℝ) else 0)]
  rw [← average_fixed (X := K → A) ((q : ℝ) / Fintype.card N)]
  unfold average
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro ω _
  let hit := Finset.univ.filter fun n => select n (t.run ω) ∈ visited t ω
  have small : hit.card ≤ q :=
    (Finset.card_le_card_of_injOn (fun n => select n (t.run ω))
      (fun _ hn => (Finset.mem_filter.mp hn).2) (injective (t.run ω)).injOn).trans
      (visited_le t ω limit)
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr small) (Nat.cast_nonneg _)

end
end Whiteout.CoinOracle
