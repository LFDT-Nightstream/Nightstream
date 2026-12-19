import W24ReportWords

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.W24.Raw
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators

variable {K V A X : Type} [DecidableEq K] {n fuel : ℕ}
    (sample : A → Option V) (fee : ℕ)

/-- Query a raw stream only on a cache miss. An exhausted stream or a failed
bounded sampler stops the solver immediately. -/
def lookup : OracleComp K V X → (K → Option V) → (n : ℕ) → (Fin n → A) → Steps (Option X)
  | .done out, _, _, _ => .done (some out)
  | .query key next, cache, n, tape =>
    Steps.reserve (fun _ =>
      match cache key with
      | some v => lookup (next v) cache n tape
      | none =>
        match n, tape with
        | 0, _ => .done none
        | k + 1, w =>
          match sample (w 0) with
          | none => .done none
          | some v => lookup (next v) (Function.update cache key (some v)) k (Fin.tail w)) fee

theorem lookup_cost {q : OracleComp K V X} (bound : q.QueryBound fuel) (cache : K → Option V)
    (tape : Fin n → A) : (lookup sample fee q cache n tape).cost ≤ (fee + 1) * fuel := by
  induction bound generalizing cache n with
  | done => exact Nat.zero_le _
  | query key next k _ ih =>
    rw [Nat.mul_succ, Nat.add_comm]
    cases n <;> rw [lookup] <;> refine (Steps.reserve_within _ (a := _)
      (show Steps.Within _ _ ((fee + 1) * k) from ⟨rfl, ?_⟩)).2
    · split
      · exact ih _ _ _
      · exact Nat.zero_le _
    · split
      · exact ih _ _ _
      · split
        · exact Nat.zero_le _
        · exact ih _ _ _

private theorem reserve_result {Y : Type} (next : Unit → Steps Y) :
    (Steps.reserve next fee).result = (next ()).result :=
  (Steps.reserve_within fee (f := next) (p := (next ()).cost) ⟨rfl, le_rfl⟩).1

theorem lookup_eq (q : OracleComp K V X) (cache : K → Option V)
    (seen : Finset K) (saved : K → V)
    (same : ∀ k, cache k = if k ∈ seen then some (saved k) else none)
    (raw : Fin n → A) (slots : Fin n → V) (good : ∀ i, sample (raw i) = some (slots i)) :
    (lookup sample fee q cache n raw).result = Lazy.draw q seen saved n slots := by
  induction q generalizing cache seen saved n with
  | done => rfl
  | query key next ih =>
    cases n with
    | zero =>
      rw [lookup, reserve_result, Lazy.draw, same]
      by_cases old : key ∈ seen <;> simp only [old, ite_true, ite_false]
      · exact ih _ _ _ _ same _ _ good
      · rfl
    | succ n =>
      rw [lookup, reserve_result, Lazy.draw, same]
      by_cases old : key ∈ seen <;> simp only [old, ite_true, ite_false]
      · exact ih _ _ _ _ same _ _ good
      · rw [good]
        refine ih _ _ _ _ ?_ _ _ (fun i => good i.succ)
        intro k
        by_cases eq : k = key <;> simp [eq, Function.update, same]

variable [Fintype V] [Nonempty V] [Fintype A]

theorem transfer (q : OracleComp K V X) (fuel : ℕ) {ε : ℝ}
    (law : Law (sequence sample n) ε)
    (test : Option X → ℝ) (valid : Valid test) :
    (𝔼 slots : Fin n → V, test (Lazy.stream q fuel slots)) ≤
      (𝔼 raw : Fin n → A,
        test (lookup sample fee (Lazy.limit fuel q) (fun _ => none) n raw).result.join) + ε := by
  refine (law (fun slots => test (Lazy.stream q fuel slots)) (fun _ => valid _)).trans
    (add_le_add_left (Finset.expect_le_expect fun raw _ => ?_) _)
  cases ok : sequence sample n raw with
  | none => exact (valid _).1
  | some slots =>
    rw [lookup_eq sample fee _ _ ∅ (fun _ => Classical.arbitrary V) (fun _ => by simp)
      raw slots (sequence_spec sample raw slots ok)]
    exact le_rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.lookup_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.lookup_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.transfer

end ProtogaLattice.Akita.Fresh24.W24.Raw
