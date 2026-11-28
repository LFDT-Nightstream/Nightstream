import NightstreamFPrime.Spec.RandomOracle.Program
import NightstreamFPrime.Spec.HyperNova.ReverseTape

set_option autoImplicit false

namespace NightstreamFPrime.Spec.RandomOracle.OracleComp

open scoped BigOperators
variable {P A X : Type} [DecidableEq P]

def checkpoint (base : P → A) (pivot : P) : OracleComp P A X → List P × OracleComp P A X
  | .done x => ([], .done x)
  | .query p k =>
    if p = pivot then ([], .query p k)
    else let (seen, rest) := checkpoint base pivot (k (base p))
         (p :: seen, rest)

theorem checkpoint_run (c : OracleComp P A X) (base : P → A) (p : P) (a : A) :
    (checkpoint base p c).2.run (Function.update base p a) = c.run (Function.update base p a) := by
  induction c with
  | done => rfl
  | query q k ih =>
    by_cases h : q = p
    · simp [checkpoint, h]
    · simpa [checkpoint, h, run, Function.update_of_ne h] using ih (base q)

theorem checkpoint_queries (c : OracleComp P A X) (base : P → A) (p : P) (a : A) :
    (checkpoint base p c).1 ++ (checkpoint base p c).2.queries (Function.update base p a) =
      c.queries (Function.update base p a) := by
  induction c with
  | done => rfl
  | query q k ih =>
    by_cases h : q = p
    · simp [checkpoint, h]
    · simpa [checkpoint, h, queries, Function.update_of_ne h] using congrArg (q :: ·) (ih (base q))

theorem checkpoint_bound {c : OracleComp P A X} {q : Nat} (cap : c.QueryBound q) (base : P → A) (p : P) :
    (checkpoint base p c).2.QueryBound (q - (checkpoint base p c).1.length) := by
  induction cap with
  | done => exact .done _ _
  | query r k n kids ih =>
    by_cases h : r = p
    · simpa [checkpoint, h] using QueryBound.query r k n kids
    · simpa [checkpoint, h] using ih (base r)

theorem checkpoint_miss {c : OracleComp P A X} {base : P → A} {p : P} (miss : p ∉ c.queries base) :
    (checkpoint base p c).2 = .done (c.run base) := by
  induction c with
  | done => rfl
  | query q k ih =>
    simp only [queries, List.mem_cons, not_or] at miss
    simpa [checkpoint, Ne.symm miss.1, run] using ih (base q) miss.2

end NightstreamFPrime.Spec.RandomOracle.OracleComp

namespace NightstreamFPrime.Spec.RandomOracle

open scoped BigOperators
variable {A X : Type}

def tryWords (trial : A → Option X) : (n : Nat) → (Fin n → A) → Option X
  | 0, _ => none
  | n+1, tape => (tryWords trial n (Fin.init tape)).orElse fun _ => trial (tape (Fin.last n))

theorem tryWords_hit {trial : A → Option X} (n : Nat) (tape : Fin n → A) (x : X)
    (won : tryWords trial n tape = some x) : ∃ i : Fin n, trial (tape i) = some x := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    simp only [tryWords] at won
    cases h : tryWords trial n (Fin.init tape) with
    | none =>
      rw [h] at won
      exact ⟨Fin.last n, won⟩
    | some y =>
      rw [h] at won
      have eq : y = x := Option.some.inj won
      obtain ⟨i,hit⟩ := ih (Fin.init tape) (eq ▸ h)
      exact ⟨i.castSucc,hit⟩

theorem tryWords_miss [Fintype A] [Nonempty A] (trial : A → Option X) (n : Nat) :
    (𝔼 tape : Fin n → A, if (tryWords trial n tape).isNone then (1 : ℝ) else 0) =
      (𝔼 a : A, if (trial a).isNone then (1 : ℝ) else 0)^n := by
  induction n with
  | zero => simp [tryWords]
  | succ n ih =>
    rw [HyperNova.ReverseTape.expect_snoc n, pow_succ, ← ih, Finset.expect_mul]
    refine Finset.expect_congr rfl fun past _ => ?_
    simp only [tryWords, Fin.init_snoc, Fin.snoc_last]
    cases h : tryWords trial n past <;> simp

end NightstreamFPrime.Spec.RandomOracle
