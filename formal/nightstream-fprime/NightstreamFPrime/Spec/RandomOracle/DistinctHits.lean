import NightstreamFPrime.Spec.RandomOracle
import Mathlib.Data.Nat.Choose.Basic

set_option autoImplicit false

namespace NightstreamFPrime.Spec.RandomOracle.DistinctHits

open scoped BigOperators
open Classical

variable {P A Out : Type} [Fintype P] [DecidableEq P] [Fintype A] [Nonempty A]

noncomputable def successes (pass : P → A → Bool) (o : P → A) (fixed : Finset P)
    (c : OracleComp P A Out) : Finset P :=
  ((c.queries o).toFinset \ fixed).filter fun p => pass p (o p)

omit [Fintype P] [Fintype A] [Nonempty A] in
private theorem at_query (pass : P → A → Bool) (o : P → A) (fixed : Finset P)
    (p : P) (next : A → OracleComp P A Out) :
    (successes pass o fixed (.query p next)).card =
      (successes pass o (insert p fixed) (next (o p))).card +
        (if p ∉ fixed ∧ pass p (o p) then 1 else 0) := by
  let tail := successes pass o (insert p fixed) (next (o p))
  have off : p ∉ tail := by simp [tail, successes]
  by_cases hit : p ∉ fixed ∧ pass p (o p)
  · have eq : successes pass o fixed (.query p next) = insert p tail := by
      ext x
      by_cases same : x = p
      · subst x; simp [successes, OracleComp.queries, hit.1, hit.2]
      · simp [successes, tail, OracleComp.queries, same]
    rw [eq, Finset.card_insert_of_notMem off, ite_eq_left hit]
  · have eq : successes pass o fixed (.query p next) = tail := by
      ext x
      by_cases same : x = p
      · subst x; simpa [successes, tail, OracleComp.queries] using hit
      · simp [successes, tail, OracleComp.queries, same]
    rw [eq, ite_eq_right hit, Nat.add_zero]

omit [Fintype P] [Fintype A] [Nonempty A] in
private theorem overlay_next (fixed : Finset P) (values o : P → A) {p : P} (fresh : p ∉ fixed) (v : A) :
    overlay fixed values (Function.update o p v) = overlay (insert p fixed) (Function.update values p v) o := by
  funext x
  by_cases same : x = p
  · subst x; simp [overlay, fresh]
  · simp [overlay, same]

private theorem bounded_from (pass : P → A → Bool) (δ : ℝ) (nonnegative : 0 ≤ δ)
    (small : ∀ p, (𝔼 a : A, if pass p a then (1:ℝ) else 0) ≤ δ)
    {c : OracleComp P A Out} {n : ℕ} (bounded : c.QueryBound n) :
    ∀ (fixed : Finset P) (values : P → A) (k : ℕ),
      (𝔼 o : P → A, if k ≤ (successes pass (overlay fixed values o) fixed c).card then (1:ℝ) else 0) ≤
        (n.choose k : ℝ)*δ^k := by
  induction bounded with
  | done output n =>
    intro fixed values k
    cases k with
    | zero => simp
    | succ k =>
      rw [Finset.expect_eq_zero (fun o _ => ite_eq_right (by simp [successes, OracleComp.queries]))]
      positivity
  | query p next n _ ih =>
    intro fixed values k
    cases k with
    | zero => simp
    | succ k =>
      by_cases prior : p ∈ fixed
      · have same (o : P → A) :
            (successes pass (overlay fixed values o) fixed (.query p next)).card =
            (successes pass (overlay fixed values o) fixed (next (values p))).card := by
          rw [at_query, Finset.insert_eq_of_mem prior, ite_eq_right (fun h => h.1 prior), Nat.add_zero]
          simp only [overlay, ite_eq_left prior]
        simp_rw [same]
        apply (ih (values p) fixed values (k+1)).trans
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.choose_le_choose (k+1) (Nat.le_succ n))
          (pow_nonneg nonnegative _)
      · let fixed' := insert p fixed
        let read := fun (v : A) (o : P → A) => overlay fixed' (Function.update values p v) o
        let count := fun (v : A) (o : P → A) => (successes pass (read v o) fixed' (next v)).card
        let indicator := fun (b : Bool) => if b then (1:ℝ) else 0
        let tail := fun (j : Nat) (v : A) (o : P → A) => if j ≤ count v o then (1:ℝ) else 0
        have step (o : P → A) (v : A) :
            (if k+1 ≤ (successes pass (overlay fixed values (Function.update o p v)) fixed (.query p next)).card
              then (1:ℝ) else 0) ≤ tail (k+1) v o + indicator (pass p v) * tail k v o := by
          have got : read v o p = v := by simp [read, fixed', overlay]
          rw [overlay_next fixed values o prior v, at_query]
          change (if k+1 ≤ (successes pass (read v o) fixed' (next (read v o p))).card +
            (if p ∉ fixed ∧ pass p (read v o p) then 1 else 0) then (1:ℝ) else 0) ≤ _
          simp only [got, prior, not_false_eq_true, true_and, tail, indicator, count]
          split_ifs <;> simp_all
        have tailBound (v : A) (j : ℕ) : (𝔼 o, tail j v o) ≤ (n.choose j : ℝ)*δ^j :=
          ih v fixed' (Function.update values p v) j
        rw [expect_update p]
        calc
          _ ≤ 𝔼 o, 𝔼 v, (tail (k+1) v o + indicator (pass p v) * tail k v o) :=
            Finset.expect_le_expect fun o _ => Finset.expect_le_expect fun v _ => step o v
          _ = 𝔼 v, ((𝔼 o, tail (k+1) v o) + indicator (pass p v) * 𝔼 o, tail k v o) := by
            rw [Finset.expect_comm]
            simp only [Finset.expect_add_distrib, Finset.mul_expect]
          _ ≤ 𝔼 v, ((n.choose (k+1) : ℝ)*δ^(k+1) + indicator (pass p v) * ((n.choose k : ℝ)*δ^k)) := by
            refine Finset.expect_le_expect fun v _ => add_le_add (tailBound v _) ?_
            exact mul_le_mul_of_nonneg_left (tailBound v _) (by dsimp [indicator]; split <;> norm_num)
          _ ≤ _ := by
            rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty, ← Finset.expect_mul,
              Nat.choose_succ_succ, Nat.cast_add, pow_succ]
            have h : (𝔼 v, indicator (pass p v)) ≤ δ := small p
            nlinarith [mul_le_mul_of_nonneg_right h (show 0 ≤ (n.choose k : ℝ)*δ^k by positivity)]

theorem tail_le (pass : P → A → Bool) (δ : ℝ) (nonnegative : 0 ≤ δ)
    (small : ∀ p, (𝔼 a : A, if pass p a then (1:ℝ) else 0) ≤ δ)
    {c : OracleComp P A Out} {n : ℕ} (bounded : c.QueryBound n) (k : ℕ) :
    (𝔼 o : P → A, if k ≤ (successes pass o ∅ c).card then (1:ℝ) else 0) ≤
      (n.choose k : ℝ)*δ^k := by
  obtain ⟨v⟩ := ‹Nonempty A›
  have eq (o : P → A) : overlay ∅ (fun _ => v) o = o := by funext p; simp [overlay]
  have h := bounded_from pass δ nonnegative small bounded ∅ (fun _ => v) k
  simp_rw [eq] at h
  exact h

end NightstreamFPrime.Spec.RandomOracle.DistinctHits
