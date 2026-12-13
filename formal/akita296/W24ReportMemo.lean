import W24ReportProbe

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.RandomOracle (OracleComp expect_update overlay)
open NightstreamFPrime.Spec.Checkpoint (expect_cons)
open scoped BigOperators

variable {K V α : Type} [DecidableEq K]

def draw : OracleComp K V α → Finset K → (K → V) → (n : ℕ) → (Fin n → V) → Option α
  | .done value, _, _, _, _ => some value
  | .query key next, seen, saved, n, tape =>
    if key ∈ seen then draw (next (saved key)) seen saved n tape
    else match n, tape with
      | 0, _ => none
      | n + 1, stream =>
        draw (next (stream 0)) (insert key seen) (Function.update saved key (stream 0))
          n (Fin.tail stream)

def bounded (σ : K → V) : OracleComp K V α → Finset K → (K → V) → ℕ → Option α
  | .done value, _, _, _ => some value
  | .query key next, seen, saved, n =>
    if key ∈ seen then bounded σ (next (saved key)) seen saved n
    else match n with
      | 0 => none
      | n + 1 => bounded σ (next (σ key)) (insert key seen)
          (Function.update saved key (σ key)) n

private theorem overwrite {seen : Finset K} {key : K} (fresh : key ∉ seen)
    (saved σ : K → V) (v : V) :
    overlay seen saved (Function.update σ key v) =
      overlay (insert key seen) (Function.update saved key v) σ := by
  funext other
  by_cases same : other = key <;> simp [overlay, same, fresh]

private theorem stable {seen : Finset K} {σ τ saved : K → V}
    (agree : ∀ k ∉ seen, σ k = τ k) (q : OracleComp K V α) (n : ℕ) :
    bounded σ q seen saved n = bounded τ q seen saved n := by
  induction q generalizing seen saved n with
  | done => rfl
  | query key next ih =>
    rw [bounded.eq_def σ, bounded.eq_def τ]
    dsimp only
    split
    · exact ih _ agree _
    · rename_i fresh
      cases n with
      | zero => rfl
      | succ n =>
        rw [agree key fresh]
        exact ih _ (fun k hk => agree k (fun h => hk (Finset.mem_insert_of_mem h))) _

theorem bounded_complete (σ : K → V) (q : OracleComp K V α) (seen : Finset K)
    (saved : K → V) {n : ℕ} (fits : (q.queries (overlay seen saved σ)).length ≤ n) :
    bounded σ q seen saved n = some (q.run (overlay seen saved σ)) := by
  induction q generalizing seen saved n with
  | done => rfl
  | query key next ih =>
    rw [bounded.eq_def, OracleComp.run]
    dsimp only
    rw [OracleComp.queries, List.length_cons] at fits
    by_cases old : key ∈ seen
    · have eq : overlay seen saved σ key = saved key := by simp [overlay, old]
      rw [eq] at fits
      rw [ite_eq_left old, eq]
      exact ih _ _ _ (by omega)
    · have eq : overlay seen saved σ key = σ key := by simp [overlay, old]
      have same : overlay seen saved σ =
          overlay (insert key seen) (Function.update saved key (σ key)) σ := by
        simpa using overwrite old saved σ (σ key)
      rw [eq, same] at fits
      rw [ite_eq_right old, eq, same]
      cases n with
      | zero => omega
      | succ n => exact ih _ _ _ (Nat.le_of_succ_le_succ fits)

variable [Fintype K] [Fintype V] [Nonempty V]

theorem draw_eq (q : OracleComp K V α) (seen : Finset K) (saved : K → V)
    (n : ℕ) (test : Option α → ℝ) :
    (𝔼 tape, test (draw q seen saved n tape)) =
    (𝔼 σ : K → V, test (bounded σ q seen saved n)) := by
  induction q generalizing seen saved n with
  | done => simp [draw, bounded, Finset.expect_const]
  | query key next ih =>
    by_cases old : key ∈ seen
    · cases n <;> simp only [draw, bounded, ite_eq_left old] <;> exact ih _ _ _ _
    cases n with
    | zero => simp [draw, bounded, old, Finset.expect_const]
    | succ n =>
      rw [expect_cons, expect_update key, Finset.expect_comm (s := Finset.univ (α := K → V))]
      refine Finset.expect_congr rfl fun v _ => ?_
      simp only [draw, bounded, ite_eq_right old, Fin.cons_zero, Fin.tail_cons, Function.update_self]
      rw [ih]
      exact Finset.expect_congr rfl fun σ _ => congrArg test
        (stable (fun k hk => (Function.update_of_ne (fun same => hk (same ▸ Finset.mem_insert_self _ _) : k ≠ key) v σ).symm) _ _)

/-- The simulator reads from a finite iid tape only when it encounters a new
cell. Repeated requests, including those in different rewinds, read the cache. -/
noncomputable def memo (q : OracleComp K V α) {n : ℕ} (tape : Fin n → V) : Option α :=
  draw q ∅ (fun _ => Classical.arbitrary V) n tape

theorem memo_le (q : OracleComp K V α) {n : ℕ} (positive : 0 < n)
    (test : Option α → ℝ) (range : ∀ x, 0 ≤ test x ∧ test x ≤ 1) :
    (𝔼 tape : Fin n → V, test (memo q tape)) ≤
    (𝔼 σ : K → V, test (some (q.run σ))) +
      (𝔼 σ : K → V, ((q.queries σ).length : ℝ)) / n := by
  unfold memo
  rw [draw_eq, Finset.expect_div, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun σ _ => ?_
  by_cases enough : (q.queries σ).length ≤ n
  · have same : overlay ∅ (fun _ => Classical.arbitrary V) σ = σ := by ext; simp [overlay]
    have ok := bounded_complete σ q ∅ (fun _ => Classical.arbitrary V) (n := n)
      (by rwa [same])
    rw [same] at ok
    rw [ok]
    exact le_add_of_nonneg_right (by positivity)
  · have tail : (1 : ℝ) ≤ ((q.queries σ).length : ℝ) / n := by
      rw [le_div_iff₀ (by positivity), one_mul]
      exact_mod_cast Nat.le_of_lt (Nat.lt_of_not_le enough)
    exact (range _).2.trans (tail.trans (le_add_of_nonneg_left (range _).1))

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.draw_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.memo_le

end ProtogaLattice.Akita.Fresh24.W24.Lazy
