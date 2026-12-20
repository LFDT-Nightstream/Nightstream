import K30Bundle

set_option autoImplicit false
set_option maxRecDepth 8192
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Families

open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators

variable {ι : Type}

abbrev Joint (I : ι → Type) (Wire Coord Slot : Type) (total : ℕ) :=
  OracleComp ((j : ι) × I j × Address Wire total) (Option Coord → Slot) (∀ j, I j → ℕ → Wire)

abbrev Sample (I : ι → Type) (Wire Coord Slot : Type) (total b : ℕ) :=
  ∀ j, Bundle.Sample (I j) Wire Coord Slot total b

variable {I : ι → Type} {Wire Coord Slot : Type} {total b q : ℕ}

def table (s : Sample I Wire Coord Slot total b) (key : (j : ι) × I j × Address Wire total) :=
  Bundle.table (s key.1) key.2

variable [DecidableEq ι]

def project (p : Joint I Wire Coord Slot total) (i : ι) (s : Sample I Wire Coord Slot total b) :
    Bundle.Joint (I i) Wire Coord Slot total :=
  match p with
  | .done out => .done (out i)
  | .query key next =>
    if h : key.1 = i then .query (h ▸ key.2) fun value => project (next value) i s
    else project (next (table s key)) i s

variable (p : Joint I Wire Coord Slot total) (i : ι) (s : Sample I Wire Coord Slot total b)

theorem project_update (coin : Bundle.Sample (I i) Wire Coord Slot total b) :
    project p i (Function.update s i coin) = project p i s := by
  induction p with
  | done => rfl
  | query key next ih =>
    by_cases h : key.1 = i
    · simp only [project, dite_eq_left h, ih]
    · simp only [project, dite_eq_right h, table, Function.update_of_ne h, ih]

theorem run_project :
    (project p i s).run (Bundle.table (s i)) = p.run (table s) i := by
  induction p with
  | done => rfl
  | query key next ih =>
    obtain ⟨j, a⟩ := key
    by_cases h : j = i
    · subst j
      rw [project, dite_eq_left rfl, OracleComp.run, ih, OracleComp.run]
      rfl
    · rw [project, dite_eq_right h, ih, OracleComp.run]

theorem run_fork (coin : Bundle.Sample (I i) Wire Coord Slot total b) :
    (project p i s).run (Bundle.table coin) = p.run (table (Function.update s i coin)) i := by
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

def keep (key : (j : ι) × I j × Address Wire total) : Option (I i × Address Wire total) :=
  if h : key.1 = i then some (h ▸ key.2) else none

theorem queries_project :
    (project p i s).queries (Bundle.table (s i)) = (p.queries (table s)).filterMap (keep i) := by
  induction p with
  | done => rfl
  | query key next ih =>
    obtain ⟨j, a⟩ := key
    rw [project, OracleComp.queries, List.filterMap_cons, keep]
    by_cases h : j = i
    · subst j
      rw [dite_eq_left rfl, dite_eq_left rfl, OracleComp.queries, ih]
      rfl
    · rw [dite_eq_right h, dite_eq_right h, ih]

theorem fork_queries (bounded : p.QueryBound q) (coin : Bundle.Sample (I i) Wire Coord Slot total b) :
    let whole := p.queries (table (Function.update s i coin))
    (project p i s).queries (Bundle.table coin) = whole.filterMap (keep i) ∧ whole.length ≤ q := by
  refine ⟨?_, bounded.queries_length_le _⟩
  simpa only [project_update, Function.update_self] using queries_project p i (Function.update s i coin)

section

variable [∀ j, DecidableEq (I j)]

theorem packet_fork (bounded : p.QueryBound q) (j : I i) (coin : Bundle.Coins Wire Coord Slot total b) :
    let fork := Function.update s i (Function.update (s i) j coin)
    let localProver := Bundle.project (project p i s) j (s i)
    localProver.QueryBound q ∧ localProver.run coin.1 = p.run (table fork) i j ∧
      (p.queries (table fork)).length ≤ q := by
  refine ⟨Bundle.bound_project _ j _ (bound_project p i s bounded), ?_, bounded.queries_length_le _⟩
  exact (Bundle.run_fork (project p i s) j (s i) coin).trans
    (congrFun (run_fork p i s (Function.update (s i) j coin)) j)

end

section

variable {Result : Type} (order : List ι)
  (solver : ∀ j, Bundle.Joint (I j) Wire Coord Slot total → Bundle.Sample (I j) Wire Coord Slot total b →
    Option Result)
  (win : Result → Prop) [DecidablePred win]

def select : Option Result :=
  (order.filterMap fun j => solver j (project p j s) (s j)).find? fun result => decide (win result)

theorem select_iff (covers : ∀ j, j ∈ order) :
    (∃ result, select p s order solver win = some result ∧ win result) ↔
      ∃ j result, solver j (project p j s) (s j) = some result ∧ win result := by
  constructor
  · rintro ⟨result, found, won⟩
    obtain ⟨j, _, eq⟩ := List.mem_filterMap.mp (List.mem_of_find?_eq_some found)
    exact ⟨j, result, eq, won⟩
  · rintro ⟨j, result, eq, won⟩
    have hit : (select p s order solver win).isSome :=
      List.find?_isSome.mpr ⟨result, List.mem_filterMap.mpr ⟨j, covers j, eq⟩, decide_eq_true won⟩
    obtain ⟨x, found⟩ := Option.isSome_iff_exists.mp hit
    exact ⟨x, found, of_decide_eq_true (List.find?_some (p := fun y => decide (win y)) found)⟩

end

attribute [local instance low] Classical.propDecidable

variable [Fintype ι] [∀ j, Fintype (I j)] [∀ j, DecidableEq (I j)]
  [Finite Wire] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]

theorem resample {A : ι → Type} [∀ j, Fintype (A j)] [∀ j, Nonempty (A j)]
    (value : (∀ j, A j) → ℝ) :
    (𝔼 t, value t) = 𝔼 t, 𝔼 coin, value (Function.update t i coin) := by
  let swap : ((∀ j, A j) × A i) ≃ ((∀ j, A j) × A i) :=
    { toFun := fun pair => (Function.update pair.1 i pair.2, pair.1 i)
      invFun := fun pair => (Function.update pair.1 i pair.2, pair.1 i)
      left_inv := fun pair => by simp
      right_inv := fun pair => by simp }
  have h := Fintype.expect_equiv swap (fun x => value (Function.update x.1 i x.2))
    (fun x => value x.1) fun _ => rfl
  rw [← Finset.univ_product_univ, Finset.expect_product, Finset.expect_product] at h
  simpa only [Finset.expect_const Finset.univ_nonempty] using h.symm

theorem marginal
    (f : Bundle.Joint (I i) Wire Coord Slot total → Bundle.Sample (I i) Wire Coord Slot total b → ℝ) :
    (𝔼 s : Sample I Wire Coord Slot total b, f (project p i s) (s i)) =
      𝔼 s : Sample I Wire Coord Slot total b, 𝔼 coin, f (project p i s) coin := by
  rw [resample i]
  simp only [project_update, Function.update_self]

theorem mean_le (h : p.QueryBound q)
    (f : Bundle.Joint (I i) Wire Coord Slot total → Bundle.Sample (I i) Wire Coord Slot total b → ℝ)
    {bound : ℝ} (localBound : ∀ a, a.QueryBound q → (𝔼 coin, f a coin) ≤ bound) :
    (𝔼 s : Sample I Wire Coord Slot total b, f (project p i s) (s i)) ≤ bound := by
  rw [marginal]
  exact Finset.expect_le Finset.univ_nonempty fun s _ => localBound _ (bound_project p i s h)

theorem sum_le (h : p.QueryBound q)
    (f : (j : ι) → Bundle.Joint (I j) Wire Coord Slot total → Bundle.Sample (I j) Wire Coord Slot total b → ℝ)
    {bound : ι → ℝ} (localBound : ∀ j a, a.QueryBound q → (𝔼 coin, f j a coin) ≤ bound j) :
    (𝔼 t : Sample I Wire Coord Slot total b, ∑ j, f j (project p j t) (t j)) ≤ ∑ j, bound j := by
  rw [Finset.expect_sum_comm]
  exact Finset.sum_le_sum fun j _ => mean_le p j h (f j) (localBound j)

omit [DecidableEq ι] in
theorem indicator_le (bad : ι → Prop) :
    (if ∃ j, bad j then (1 : ℝ) else 0) ≤ ∑ j, if bad j then (1 : ℝ) else 0 := by
  split
  next yes =>
    obtain ⟨j, hit⟩ := yes
    have one := Finset.single_le_sum (f := fun a => if bad a then (1 : ℝ) else 0)
      (s := Finset.univ) (fun _ _ => by split <;> norm_num) (Finset.mem_univ j)
    rwa [ite_eq_left hit] at one
  next => exact Finset.sum_nonneg fun _ _ => by split <;> norm_num

theorem union_le (h : p.QueryBound q)
    (bad : (j : ι) → Bundle.Joint (I j) Wire Coord Slot total → Bundle.Sample (I j) Wire Coord Slot total b → Prop)
    {bound : ι → ℝ} (localBound : ∀ j a, a.QueryBound q →
      (𝔼 coin, if bad j a coin then (1 : ℝ) else 0) ≤ bound j) :
    (𝔼 t : Sample I Wire Coord Slot total b,
      if ∃ j, bad j (project p j t) (t j) then (1 : ℝ) else 0) ≤ ∑ j, bound j :=
  (Finset.expect_le_expect fun t _ => indicator_le (fun j => bad j (project p j t) (t j))).trans
    (sum_le p h (fun j a coin => if bad j a coin then 1 else 0) localBound)

theorem mean_le_add (h : p.QueryBound q)
    (f g : Bundle.Joint (I i) Wire Coord Slot total → Bundle.Sample (I i) Wire Coord Slot total b → ℝ)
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
    (bad : (j : ι) → Bundle.Joint (I j) Wire Coord Slot total → Bundle.Sample (I j) Wire Coord Slot total b → Prop)
    (g : (j : ι) → Bundle.Joint (I j) Wire Coord Slot total → Bundle.Sample (I j) Wire Coord Slot total b → ℝ)
    {bound : ι → ℝ} (localBound : ∀ j a, a.QueryBound q →
      (𝔼 coin, if bad j a coin then (1 : ℝ) else 0) ≤ bound j + 𝔼 coin, g j a coin) :
    (𝔼 t : Sample I Wire Coord Slot total b,
      if ∃ j, bad j (project p j t) (t j) then (1 : ℝ) else 0) ≤
      (∑ j, bound j) + 𝔼 t : Sample I Wire Coord Slot total b, ∑ j, g j (project p j t) (t j) := by
  refine (Finset.expect_le_expect fun t _ => indicator_le
    (fun j => bad j (project p j t) (t j))).trans ?_
  rw [Finset.expect_sum_comm, Finset.expect_sum_comm, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j _ => mean_le_add p j h
    (fun a coin => if bad j a coin then 1 else 0) (g j) (localBound j)

end ProtogaLattice.Akita.K30.Families

#audit_axioms ProtogaLattice.Akita.K30.Families.project_update
#audit_axioms ProtogaLattice.Akita.K30.Families.run_project
#audit_axioms ProtogaLattice.Akita.K30.Families.run_fork
#audit_axioms ProtogaLattice.Akita.K30.Families.bound_project
#audit_axioms ProtogaLattice.Akita.K30.Families.fork_queries
#audit_axioms ProtogaLattice.Akita.K30.Families.resample
#audit_axioms ProtogaLattice.Akita.K30.Families.indicator_le
#audit_axioms ProtogaLattice.Akita.K30.Families.marginal
#audit_axioms ProtogaLattice.Akita.K30.Families.mean_le
#audit_axioms ProtogaLattice.Akita.K30.Families.sum_le
#audit_axioms ProtogaLattice.Akita.K30.Families.union_le
#audit_axioms ProtogaLattice.Akita.K30.Families.mean_le_add
#audit_axioms ProtogaLattice.Akita.K30.Families.union_le_add
#audit_axioms ProtogaLattice.Akita.K30.Families.packet_fork
#audit_axioms ProtogaLattice.Akita.K30.Families.select_iff
