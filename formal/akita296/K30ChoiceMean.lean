import K30Choice
import K30Families

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Choice

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators

variable {I : Type} [DecidableEq I] {Key Reply Coin Out : I → Type}

abbrev Bank (Coin : I → Type) := ∀ i, Coin i

def tables (read : ∀ i, Coin i → Key i → Reply i) (b : Bank Coin) : Tables Key Reply :=
  fun i => read i (b i)

def castOut (fallback : ∀ i, Out i) (i : I) (o : Σ j, Out j) : Out i :=
  if h : o.1 = i then h ▸ o.2 else fallback i

namespace Producer

variable (p : Producer Key Reply (Σ i, Out i)) (read : ∀ i, Coin i → Key i → Reply i)
  (fallback : ∀ i, Out i) (i : I) (b : Bank Coin)

def localProver := p.project i (tables read b) (castOut fallback i)

theorem returned :
    (p.localProver read fallback i b).run (read i (b i)) =
      castOut fallback i (p.run (tables read b)) := by
  unfold localProver
  rw [run_project]
  have eq : read i (b i) = tables read b i := rfl
  rw [eq, Function.update_eq_self]

theorem selected (o : Out i) (chosen : p.run (tables read b) = ⟨i, o⟩) :
    (p.localProver read fallback i b).run (read i (b i)) = o := by
  rw [returned, chosen]
  simp [castOut]

theorem original_log :
    p.observeFrom i (tables read b) (((p.localProver read fallback i b).queries (read i (b i))).map
      fun k => (k, read i (b i) k)) = p.observed (tables read b) := by
  unfold localProver
  rw [observeFrom_project]
  have eq : read i (b i) = tables read b i := rfl
  rw [eq, Function.update_eq_self]

theorem other_tables (coin : Coin i) :
    p.localProver read fallback i (Function.update b i coin) = p.localProver read fallback i b := by
  have eq : tables read (Function.update b i coin) =
      Function.update (tables read b) i (read i coin) := by
    funext j
    by_cases h : j = i
    · subst j
      simp [tables]
    · simp [tables, h]
  unfold localProver
  rw [eq, project_update]

def charge (f : ∀ j, OracleComp (Key j) (Reply j) (Out j) → Coin j → ℝ) : ℝ :=
  let j := (p.run (tables read b)).1
  f j (p.localProver read fallback j b) (b j)

variable [Fintype I] [∀ j, Fintype (Coin j)] [∀ j, Nonempty (Coin j)]

theorem marginal (f : OracleComp (Key i) (Reply i) (Out i) → Coin i → ℝ) :
    (𝔼 t : Bank Coin, f (p.localProver read fallback i t) (t i)) =
      𝔼 t : Bank Coin, 𝔼 coin, f (p.localProver read fallback i t) coin := by
  rw [K30.Families.resample i]
  simp only [other_tables, Function.update_self]

theorem charge_le {q : ℕ} (budget : p.QueryBound q)
    (f : ∀ j, OracleComp (Key j) (Reply j) (Out j) → Coin j → ℝ)
    (positive : ∀ j a t, 0 ≤ f j a t)
    {limit : I → ℝ} (bounded : ∀ j a, a.QueryBound q → (𝔼 t, f j a t) ≤ limit j) :
    (𝔼 t, p.charge read fallback t f) ≤ ∑ j, limit j := by
  refine le_trans (Finset.expect_le_expect (g := fun t => ∑ j,
    f j (p.localProver read fallback j t) (t j)) ?_) ?_
  · intro t _
    exact Finset.single_le_sum (fun j _ => positive j _ _) (Finset.mem_univ _)
  rw [Finset.expect_sum_comm]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [marginal]
  exact Finset.expect_le Finset.univ_nonempty fun t _ =>
    bounded j _ (budget.project j (tables read t) (castOut fallback j))

end Producer
end ProtogaLattice.Akita.Choice

#audit_axioms ProtogaLattice.Akita.Choice.Producer.returned
#audit_axioms ProtogaLattice.Akita.Choice.Producer.selected
#audit_axioms ProtogaLattice.Akita.Choice.Producer.original_log
#audit_axioms ProtogaLattice.Akita.Choice.Producer.other_tables
#audit_axioms ProtogaLattice.Akita.Choice.Producer.marginal
#audit_axioms ProtogaLattice.Akita.Choice.Producer.charge_le
