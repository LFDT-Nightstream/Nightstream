import W24ReportMemo

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.RandomOracle (OracleComp overlay)
open scoped BigOperators

variable {K V α : Type} {fuel n : ℕ}

def limit : ℕ → OracleComp K V α → OracleComp K V (Option α)
  | _, .done out => .done (some out)
  | 0, .query _ _ => .done none
  | k + 1, .query key next => .query key (fun v => limit k (next v))

theorem limit_bound (fuel : ℕ) (q : OracleComp K V α) :
    (limit fuel q).QueryBound fuel := by
  induction q generalizing fuel with
  | done out => cases fuel <;> exact .done _ _
  | query key next ih =>
    cases fuel with
    | zero => exact .done _ _
    | succ k => exact .query _ _ _ fun v => ih v k

theorem limit_result (fuel : ℕ) (q : OracleComp K V α) (σ : K → V) :
    (limit fuel q).run σ = if (q.queries σ).length ≤ fuel then some (q.run σ) else none := by
  induction q generalizing fuel with
  | done out => simp [limit, OracleComp.run, OracleComp.queries]
  | query key next ih =>
    cases fuel <;> simp [limit, OracleComp.run, OracleComp.queries, ih]

variable [DecidableEq K]

/-- Reserve one fee before each lookup. It covers the cache test, the draw on a
miss, and evaluating the continuation up to its next request or final output. -/
def paidDraw (fee : ℕ) : OracleComp K V α → Finset K → (K → V) → (n : ℕ) →
    (Fin n → V) → Steps (Option α)
  | .done value, _, _, _, _ => .done (some value)
  | .query key next, seen, saved, n, tape =>
    Steps.reserve (fun _ =>
      if key ∈ seen then paidDraw fee (next (saved key)) seen saved n tape
      else match n, tape with
        | 0, _ => .done none
        | k + 1, stream =>
          paidDraw fee (next (stream 0)) (insert key seen) (Function.update saved key (stream 0))
            k (Fin.tail stream)) fee

theorem paidDraw_within (fee : ℕ) {q : OracleComp K V α} (bounded : q.QueryBound fuel)
    (seen : Finset K) (saved : K → V) (tape : Fin n → V) :
    (paidDraw fee q seen saved n tape).Within (draw q seen saved n tape) ((fee + 1) * fuel) := by
  induction bounded generalizing seen saved n with
  | done => exact Steps.done_within _ _
  | query key next k _ ih =>
    rw [Nat.mul_succ, Nat.add_comm]
    cases n with
    | zero =>
      rw [paidDraw, draw]
      refine Steps.reserve_within _ ?_
      split
      · exact ih _ _ _ _
      · exact Steps.done_within _ _
    | succ n =>
      rw [paidDraw, draw]
      refine Steps.reserve_within _ ?_
      split <;> exact ih _ _ _ _

variable [Nonempty V]

noncomputable def stream (q : OracleComp K V α) (fuel : ℕ) (tape : Fin n → V) : Option α :=
  (memo (limit fuel q) tape).join

theorem stream_eq [Fintype K] [Fintype V] (q : OracleComp K V α)
    (enough : fuel ≤ n) (test : Option α → ℝ) :
    (𝔼 tape : Fin n → V, test (stream q fuel tape)) =
      𝔼 σ : K → V, test (if (q.queries σ).length ≤ fuel then some (q.run σ) else none) := by
  unfold stream memo
  rw [draw_eq _ _ _ _ (fun out => test out.join)]
  refine Finset.expect_congr rfl fun σ _ => ?_
  have same : overlay ∅ (fun _ => Classical.arbitrary V) σ = σ := by ext; simp [overlay]
  have h := bounded_complete σ (limit fuel q) ∅ (fun _ => Classical.arbitrary V)
    (((limit_bound fuel q).queries_length_le _).trans enough)
  rw [same, limit_result] at h
  rw [h, Option.join_some]

/-- Finite randomness in the solver direction. An iid stream with at least
`fuel` slots loses only the probability of more than `fuel` oracle requests. -/
theorem ideal_le_stream [Fintype K] [Fintype V] (q : OracleComp K V α)
    (enough : fuel ≤ n) (positive : 0 < fuel)
    (test : Option α → ℝ) (range : ∀ out, 0 ≤ test out ∧ test out ≤ 1) :
    (𝔼 σ : K → V, test (some (q.run σ))) ≤
      (𝔼 σ : K → V, ((q.queries σ).length : ℝ)) / fuel +
        (𝔼 tape : Fin n → V, test (stream q fuel tape)) := by
  rw [stream_eq _ enough, Finset.expect_div, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun σ _ => ?_
  split
  · exact le_add_of_nonneg_left (by positivity)
  · rename_i late
    have tail : (1 : ℝ) ≤ ((q.queries σ).length : ℝ) / fuel := by
      rw [le_div_iff₀ (by positivity), one_mul]
      exact_mod_cast Nat.le_of_lt (Nat.lt_of_not_le late)
    exact (range _).2.trans (tail.trans (le_add_of_nonneg_right (range _).1))

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.paidDraw_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.stream_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.ideal_le_stream

end ProtogaLattice.Akita.Fresh24.W24.Lazy
