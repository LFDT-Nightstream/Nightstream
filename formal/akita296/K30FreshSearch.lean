import NightstreamFPrime.Spec.RandomOracle
import Mathlib.Algebra.Order.Ring.Pow
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Search

open NightstreamFPrime.Spec.RandomOracle
open scoped BigOperators

variable {Point : Type} {n : ℕ} (row : Fin n → Point)

private def suffix : (k : ℕ) → k ≤ n → OracleComp Point (Fin (2 ^ 20)) (Option (Fin n))
  | 0, _ => .done none
  | k + 1, hk =>
    let j : Fin n := ⟨n - (k + 1), by omega⟩
    .query (row j) fun a =>
      if a = 0 then .done (some j) else suffix k (by omega)

def scan : OracleComp Point (Fin (2 ^ 20)) (Option (Fin n)) := suffix row n le_rfl

theorem scan_mem (h : Point → Fin (2 ^ 20)) {p : Point}
    (seen : p ∈ (scan row).queries h) : ∃ j, p = row j := by
  suffices ∀ (k : ℕ) (hk : k ≤ n), p ∈ (suffix row k hk).queries h → ∃ j, p = row j from
    this n le_rfl seen
  intro k hk
  induction k with
  | zero => simp [suffix, OracleComp.queries]
  | succ k ih =>
    rw [suffix, OracleComp.queries]
    intro member
    rcases List.mem_cons.mp member with front | tail
    · exact ⟨_, front⟩
    · split at tail
      · simp [OracleComp.queries] at tail
      · exact ih (by omega) tail

theorem scan_bound : (scan row).QueryBound n := by
  suffices ∀ (k : ℕ) (hk : k ≤ n), (suffix row k hk).QueryBound k from this n le_rfl
  intro k hk
  induction k with
  | zero => exact .done _ _
  | succ k ih =>
    rw [suffix]
    refine .query _ _ k fun a => ?_
    split
    · exact .done _ _
    · exact ih _

def first (h : Point → Fin (2 ^ 20)) : Option (Fin n) := (scan row).run h

private theorem suffix_none (h : Point → Fin (2 ^ 20)) (k : ℕ) (hk : k ≤ n) :
    (suffix row k hk).run h = none ↔ ∀ j : Fin n, n - k ≤ j.val → h (row j) ≠ 0 := by
  induction k with
  | zero =>
    refine ⟨fun _ j hj => ?_, fun _ => rfl⟩
    omega
  | succ k ih =>
    let i : Fin n := ⟨n - (k + 1), by omega⟩
    rw [suffix, OracleComp.run]
    by_cases hit : h (row i) = 0
    · rw [ite_eq_left hit, OracleComp.run]
      exact iff_of_false (by simp) fun all => all i le_rfl hit
    rw [ite_eq_right hit, ih]
    refine ⟨fun all j hj => ?_, fun all j hj => all j (by omega)⟩
    by_cases eq : j = i
    · exact eq.symm ▸ hit
    apply all
    have ne : j.val ≠ n - (k + 1) := fun e => eq (Fin.ext e)
    omega

theorem first_eq_none_iff (h : Point → Fin (2 ^ 20)) :
    first row h = none ↔ ∀ j, h (row j) ≠ 0 := by
  simpa [first, scan] using suffix_none row h n le_rfl

theorem first_zero (h : Point → Fin (2 ^ 20)) {j : Fin n}
    (found : first row h = some j) : h (row j) = 0 := by
  suffices ∀ (k : ℕ) (hk : k ≤ n), (suffix row k hk).run h = some j → h (row j) = 0 from
    this n le_rfl found
  intro k hk
  induction k with
  | zero => simp [suffix, OracleComp.run]
  | succ k ih =>
    rw [suffix, OracleComp.run]
    split
    · rename_i hit
      intro hj
      exact Option.some.inj hj ▸ hit
    · exact ih _

variable (trial : Fin 16 → Fin (2 ^ 25) → Point)

def Failure (h : Point → Fin (2 ^ 20)) : Prop := ∃ i, ∀ j, h (trial i j) ≠ 0

def selected (h : Point → Fin (2 ^ 20)) (i : Fin 16) : Fin (2 ^ 25) :=
  (first (trial i) h).getD 0

theorem selected_zero (h : Point → Fin (2 ^ 20)) (success : ¬ Failure trial h) (i : Fin 16) :
    h (trial i (selected trial h i)) = 0 := by
  unfold selected
  cases found : first (trial i) h with
  | none => exact (success ⟨i, (first_eq_none_iff _ _).mp found⟩).elim
  | some j => exact first_zero (trial i) h found

theorem selected_injective (h : Point → Fin (2 ^ 20))
    (inj : Function.Injective (Function.uncurry trial)) :
    Function.Injective (fun i => trial i (selected trial h i)) := by
  intro i j eq
  exact congrArg Prod.fst (inj (a₁ := (i, selected trial h i)) (a₂ := (j, selected trial h j)) eq)

def probes (h : Point → Fin (2 ^ 20)) : ℕ :=
  ∑ i, ((scan (trial i)).queries h).length

theorem probes_max (h : Point → Fin (2 ^ 20)) : probes trial h ≤ 2 ^ 29 := by
  calc
    _ ≤ ∑ _ : Fin 16, 2 ^ 25 := Finset.sum_le_sum fun i _ =>
      (scan_bound (trial i)).queries_length_le h
    _ = _ := by norm_num

noncomputable section

private def score (fee penalty : ℝ) (k : ℕ) (hk : k ≤ n) (h : Point → Fin (2 ^ 20)) : ℝ :=
  fee * ((suffix row k hk).queries h).length +
    if (suffix row k hk).run h = none then penalty else 0

private theorem score_step (fee penalty : ℝ) (k : ℕ) (hk : k + 1 ≤ n)
    (h : Point → Fin (2 ^ 20)) :
    score row fee penalty (k + 1) hk h =
      fee + if h (row ⟨n - (k + 1), by omega⟩) = 0 then 0
        else score row fee penalty k (by omega) h := by
  simp only [score, suffix, OracleComp.queries, OracleComp.run, List.length_cons, Nat.cast_add,
    Nat.cast_one]
  split
  · simp [OracleComp.queries, OracleComp.run]
  · ring

private theorem score_congr (fee penalty : ℝ) (k : ℕ) (hk : k ≤ n)
    (h h' : Point → Fin (2 ^ 20))
    (agree : ∀ j : Fin n, n - k ≤ j.val → h (row j) = h' (row j)) :
    score row fee penalty k hk h = score row fee penalty k hk h' := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [score_step, score_step, agree _ le_rfl, ih _ (fun j hj => agree j (by omega))]

private def rate : ℝ := 1 - 1 / 2 ^ 20

private theorem continue_mean (v : ℝ) :
    (𝔼 a : Fin (2 ^ 20), if a = 0 then 0 else v) = rate * v := by
  have eq (a : Fin (2 ^ 20)) :
      (if a = 0 then 0 else v) = v - (if a = 0 then v else 0) := by split <;> simp
  simp only [eq]
  rw [Finset.expect_sub_distrib, Finset.expect_const Finset.univ_nonempty,
    Finset.expect_eq_sum_div_card, Finset.sum_ite_eq']
  norm_num [rate]
  ring

variable [Fintype Point] [DecidableEq Point]

private theorem score_mean (inj : Function.Injective row) (fee penalty : ℝ)
    (k : ℕ) (hk : k ≤ n) :
    (𝔼 h, score row fee penalty k hk h) =
      fee * 2 ^ 20 * (1 - rate ^ k) + penalty * rate ^ k := by
  induction k with
  | zero => simp [score, suffix, OracleComp.queries, OracleComp.run]
  | succ k ih =>
    let i : Fin n := ⟨n - (k + 1), by omega⟩
    have same (h : Point → Fin (2 ^ 20)) (a : Fin (2 ^ 20)) :
        score row fee penalty k (by omega) (Function.update h (row i) a) =
          score row fee penalty k (by omega) h := by
      refine score_congr _ _ _ _ _ _ _ fun j hj => Function.update_of_ne ?_ _ _
      intro eq
      have hj' := congrArg Fin.val (inj eq)
      dsimp [i] at hj'
      omega
    rw [expect_update (row i)]
    simp only [score_step, same, show (⟨n - (k + 1), by omega⟩ : Fin n) = i from rfl,
      Function.update_self, Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty,
      continue_mean]
    rw [← Finset.mul_expect, ih, pow_succ]
    unfold rate
    ring

private theorem miss_le : rate ^ (2 ^ 25 : ℕ) ≤ 1 / 2 ^ 32 := by
  have pos : 0 < rate := by norm_num [rate]
  have block : rate ^ (2 ^ 20 : ℕ) ≤ 1 / 2 := by
    rw [← inv_le_inv₀ (by norm_num : (0 : ℝ) < 1 / 2) (pow_pos pos _), ← inv_pow]
    refine le_trans ?_ (one_add_mul_sub_le_pow (a := rate⁻¹) (by norm_num [rate]) (2 ^ 20))
    norm_num [rate]
  rw [show (2 ^ 25 : ℕ) = 2 ^ 20 * 32 by decide, pow_mul, ← one_pow 32 (M := ℝ), ← div_pow]
  exact pow_le_pow_left₀ (pow_nonneg pos.le _) block _

attribute [local instance low] Classical.propDecidable

theorem failure_le (inj : ∀ i, Function.Injective (trial i)) :
    (𝔼 h, if Failure trial h then (1 : ℝ) else 0) ≤ 1 / 2 ^ 28 := by
  let miss (i : Fin 16) (h : Point → Fin (2 ^ 20)) : ℝ :=
    score (trial i) 0 1 _ le_rfl h
  have each (i : Fin 16) : (𝔼 h, miss i h) ≤ 1 / 2 ^ 32 := by
    refine le_trans (le_of_eq ?_) miss_le
    simpa only [miss, zero_mul, zero_add, one_mul] using
      score_mean (trial i) (inj i) 0 1 _ le_rfl
  calc
    _ ≤ 𝔼 h, ∑ i, miss i h := by
      refine Finset.expect_le_expect fun h _ => ?_
      have nonneg (i : Fin 16) (_ : i ∈ Finset.univ) : 0 ≤ miss i h := by
        simp only [miss, score, zero_mul, zero_add]
        split <;> norm_num
      split
      · rename_i failed
        obtain ⟨i, bad⟩ := failed
        refine le_trans ?_ (Finset.single_le_sum nonneg (Finset.mem_univ i))
        have noHit := (first_eq_none_iff _ _).mpr bad
        unfold first scan at noHit
        simp only [miss, score, zero_mul, zero_add, noHit, ite_true, le_refl]
      · exact Finset.sum_nonneg nonneg
    _ ≤ ∑ _ : Fin 16, (1 : ℝ) / 2 ^ 32 := by
      rw [Finset.expect_sum_comm]
      exact Finset.sum_le_sum fun i _ => each i
    _ = _ := by norm_num

theorem probes_le (inj : ∀ i, Function.Injective (trial i)) :
    (𝔼 h, (probes trial h : ℝ)) ≤ 2 ^ 24 := by
  simp only [probes, Nat.cast_sum, Finset.expect_sum_comm]
  calc
    _ ≤ ∑ _ : Fin 16, (2 : ℝ) ^ 20 := by
      refine Finset.sum_le_sum fun i _ => ?_
      have mean := score_mean (trial i) (inj i) 1 0 _ le_rfl
      simp only [score, ite_self, add_zero, one_mul, zero_mul] at mean
      unfold scan
      rw [mean]
      exact mul_le_of_le_one_right (by positivity)
        (sub_le_self _ (pow_nonneg (by norm_num [rate]) _))
    _ = _ := by norm_num

end

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.scan
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.scan_mem
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.scan_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.first
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.first_eq_none_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.first_zero
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.Failure
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.selected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.selected_zero
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.selected_injective
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.probes
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.probes_max
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.failure_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Search.probes_le

end ProtogaLattice.Akita.K30.Fresh.Search
