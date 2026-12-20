import NightstreamFPrime.Spec.Checkpoint.Runs
import NightstreamFPrime.Spec.Compression.Akita.Extract.Transcript
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.K30.Bundle

open NightstreamFPrime.Spec.Checkpoint (Tape)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp expect_update)
open scoped BigOperators

abbrev Prover (Wire Coord Slot : Type) (total : ℕ) :=
  OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire)

abbrev Joint (I Wire Coord Slot : Type) (total : ℕ) :=
  OracleComp (I × Address Wire total) (Option Coord → Slot) (I → ℕ → Wire)

abbrev Coins (Wire Coord Slot : Type) (total b : ℕ) :=
  (Address Wire total → Option Coord → Slot) × Tape (Address Wire total) (Option Coord) Slot b total

abbrev Sample (I Wire Coord Slot : Type) (total b : ℕ) := I → Coins Wire Coord Slot total b

variable {I Wire Coord Slot : Type} {total b q : ℕ}

def table (s : Sample I Wire Coord Slot total b) (key : I × Address Wire total) :=
  (s key.1).1 key.2

variable [DecidableEq I]

def project (p : Joint I Wire Coord Slot total) (i : I) (s : Sample I Wire Coord Slot total b) :
    Prover Wire Coord Slot total :=
  match p with
  | .done out => .done (out i)
  | .query key next =>
    if key.1 = i then .query key.2 fun value => project (next value) i s
    else project (next (table s key)) i s

variable (p : Joint I Wire Coord Slot total) (i : I) (s : Sample I Wire Coord Slot total b)

theorem project_update (coin : Coins Wire Coord Slot total b) :
    project p i (Function.update s i coin) = project p i s := by
  induction p with
  | done => rfl
  | query key next ih =>
    by_cases h : key.1 = i
    · simp only [project, ite_eq_left h, ih]
    · simp only [project, ite_eq_right h, table, Function.update_of_ne h, ih]

theorem run_project :
    (project p i s).run (s i).1 = p.run (table s) i := by
  induction p with
  | done => rfl
  | query key next ih =>
    by_cases h : key.1 = i
    · rw [project, ite_eq_left h, OracleComp.run, ih, OracleComp.run, table, h]
    · simp only [project, ite_eq_right h, OracleComp.run, ih]

theorem run_fork (coin : Coins Wire Coord Slot total b) :
    (project p i s).run coin.1 = p.run (table (Function.update s i coin)) i := by
  simpa only [project_update, Function.update_self] using run_project p i (Function.update s i coin)

private theorem weaken {A B C : Type} {f : OracleComp A B C} (h : f.QueryBound q) :
    f.QueryBound (q + 1) := by
  induction h with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

theorem bound_project (h : p.QueryBound q) : (project p i s).QueryBound q := by
  induction h with
  | done => exact .done _ _
  | query key next _ _ ih =>
    rw [project]
    split
    · exact .query _ _ _ ih
    · exact weaken (ih _)

attribute [local instance low] Classical.propDecidable
set_option synthInstance.maxSize 512

variable [Fintype I] [Finite Wire] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]

theorem marginal (f : Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℝ) :
    (𝔼 s : Sample I Wire Coord Slot total b, f (project p i s) (s i)) =
      𝔼 s : Sample I Wire Coord Slot total b, 𝔼 coin, f (project p i s) coin := by
  rw [expect_update i]
  simp only [project_update, Function.update_self]

theorem mean_le (h : p.QueryBound q)
    (f : Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℝ)
    {bound : ℝ} (localBound : ∀ a, a.QueryBound q → (𝔼 coin, f a coin) ≤ bound) :
    (𝔼 s : Sample I Wire Coord Slot total b, f (project p i s) (s i)) ≤ bound := by
  rw [marginal]
  exact Finset.expect_le Finset.univ_nonempty fun s _ => localBound _ (bound_project p i s h)

theorem sum_le (h : p.QueryBound q)
    (f : I → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℝ)
    {bound : I → ℝ} (localBound : ∀ j a, a.QueryBound q → (𝔼 coin, f j a coin) ≤ bound j) :
    (𝔼 t : Sample I Wire Coord Slot total b, ∑ j, f j (project p j t) (t j)) ≤ ∑ j, bound j := by
  rw [Finset.expect_sum_comm]
  exact Finset.sum_le_sum fun j _ => mean_le p j h (f j) (localBound j)

omit [DecidableEq I] in
private theorem indicator_le (bad : I → Prop) :
    (if ∃ j, bad j then (1 : ℝ) else 0) ≤ ∑ j, if bad j then (1 : ℝ) else 0 := by
  split
  next yes =>
    obtain ⟨j, hit⟩ := yes
    have one := Finset.single_le_sum (f := fun a => if bad a then (1 : ℝ) else 0)
      (s := Finset.univ) (fun _ _ => by split <;> norm_num) (Finset.mem_univ j)
    rwa [ite_eq_left hit] at one
  next => exact Finset.sum_nonneg fun _ _ => by split <;> norm_num

theorem union_le (h : p.QueryBound q)
    (bad : I → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → Prop)
    {bound : I → ℝ} (localBound : ∀ j a, a.QueryBound q →
      (𝔼 coin, if bad j a coin then (1 : ℝ) else 0) ≤ bound j) :
    (𝔼 t : Sample I Wire Coord Slot total b,
      if ∃ j, bad j (project p j t) (t j) then (1 : ℝ) else 0) ≤ ∑ j, bound j :=
  (Finset.expect_le_expect fun t _ => indicator_le (fun j => bad j (project p j t) (t j))).trans
    (sum_le p h (fun j a coin => if bad j a coin then 1 else 0) localBound)

theorem mean_le_add (h : p.QueryBound q)
    (f g : Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℝ)
    {bound : ℝ} (localBound : ∀ a, a.QueryBound q →
      (𝔼 coin, f a coin) ≤ bound + 𝔼 coin, g a coin) :
    (𝔼 t : Sample I Wire Coord Slot total b, f (project p i t) (t i)) ≤
      bound + 𝔼 t : Sample I Wire Coord Slot total b, g (project p i t) (t i) := by
  rw [← sub_le_iff_le_add, ← Finset.expect_sub_distrib]
  apply mean_le p i h (fun a coin => f a coin - g a coin)
  intro a ha
  rw [Finset.expect_sub_distrib, sub_le_iff_le_add]
  exact localBound a ha

theorem union_le_add (h : p.QueryBound q)
    (bad : I → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → Prop)
    (g : I → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℝ)
    {bound : I → ℝ} (localBound : ∀ j a, a.QueryBound q →
      (𝔼 coin, if bad j a coin then (1 : ℝ) else 0) ≤ bound j + 𝔼 coin, g j a coin) :
    (𝔼 t : Sample I Wire Coord Slot total b,
      if ∃ j, bad j (project p j t) (t j) then (1 : ℝ) else 0) ≤
      (∑ j, bound j) + 𝔼 t : Sample I Wire Coord Slot total b, ∑ j, g j (project p j t) (t j) := by
  refine (Finset.expect_le_expect fun t _ => indicator_le
    (fun j => bad j (project p j t) (t j))).trans ?_
  rw [Finset.expect_sum_comm, Finset.expect_sum_comm, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j _ => mean_le_add p j h
    (fun a coin => if bad j a coin then 1 else 0) (g j) (localBound j)

theorem advice_le {A : Type} [Fintype A] (prover : A → Joint I Wire Coord Slot total)
    (h : ∀ advice, (prover advice).QueryBound q)
    (f : A → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℝ)
    {bound : A → ℝ} (localBound : ∀ advice a, a.QueryBound q →
      (𝔼 coin, f advice a coin) ≤ bound advice) :
    (𝔼 advice, 𝔼 t : Sample I Wire Coord Slot total b,
      f advice (project (prover advice) i t) (t i)) ≤ 𝔼 advice, bound advice :=
  Finset.expect_le_expect fun a _ => mean_le (prover a) i (h a) (f a) (localBound a)

end ProtogaLattice.Akita.K30.Bundle

#audit_axioms ProtogaLattice.Akita.K30.Bundle.run_project
#audit_axioms ProtogaLattice.Akita.K30.Bundle.run_fork
#audit_axioms ProtogaLattice.Akita.K30.Bundle.bound_project
#audit_axioms ProtogaLattice.Akita.K30.Bundle.marginal
#audit_axioms ProtogaLattice.Akita.K30.Bundle.mean_le
#audit_axioms ProtogaLattice.Akita.K30.Bundle.sum_le
#audit_axioms ProtogaLattice.Akita.K30.Bundle.union_le
#audit_axioms ProtogaLattice.Akita.K30.Bundle.mean_le_add
#audit_axioms ProtogaLattice.Akita.K30.Bundle.union_le_add
#audit_axioms ProtogaLattice.Akita.K30.Bundle.advice_le
