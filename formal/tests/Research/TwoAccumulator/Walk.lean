import tests.Research.TwoAccumulator.ReverseStages

/-! # History reconstruction with a fixed view and local reader costs -/

namespace ProtogaLattice.Research.TwoAccumulator.LocalWalk
open ProtogaLattice.Research.TwoAccumulator.ReverseStages
open scoped BigOperators ENNReal

variable {V A X Tape View : Type}
variable (back : V → A → V) (read : View → V → A × ℕ)

def scan (view : View) : ℕ → V → List A × ℕ
  | 0, _ => ([], 0)
  | n + 1, v =>
    let a := read view v
    let next := scan view n (back v a.1)
    (a.1 :: next.1, a.2 + next.2)

def atStep (view : View) (v : V) : ℕ → V
  | 0 => v
  | i + 1 => back (atStep view v i) (read view (atStep view v i)).1

theorem step_first (view : View) (v : V) (i : ℕ) :
    atStep back read view v (i + 1) =
      atStep back read view (back v (read view v).1) i := by
  induction i with
  | zero => rfl
  | succ i ih => rw [atStep, ih]; rfl

theorem size (view : View) (n : ℕ) (v : V) :
    (scan back read view n v).1.length = n := by
  induction n generalizing v with
  | zero => rfl
  | succ n ih => simp only [scan, List.length_cons, ih]

theorem answers (view : View) (n i : ℕ) (v : V) (hi : i < n) :
    let xs := (scan back read view n v).1
    visitAfter back v (xs.take i) = atStep back read view v i ∧
    xs[i]? = some (read view (atStep back read view v i)).1 := by
  induction n generalizing i v with
  | zero => omega
  | succ n ih =>
    cases i with
    | zero => exact ⟨rfl, rfl⟩
    | succ i =>
      simp only [scan, visitAfter_cons, List.getElem?_cons_succ, step_first]
      exact ih _ _ (by omega)

theorem time (view : View) (n c : ℕ) (v : V)
    (priced : ∀ i < n, (read view (atStep back read view v i)).2 ≤ c) :
    (scan back read view n v).2 ≤ n * c := by
  induction n generalizing v with
  | zero => simp [scan]
  | succ n ih =>
    have lead : (read view v).2 ≤ c := priced 0 (by omega)
    have rest := ih (back v (read view v).1) (fun i hi => by
      rw [← step_first]; exact priced _ (by omega))
    simp only [scan, Nat.succ_mul]
    omega

variable (attempt : V → Option X) (works : X → Prop) (ok : X → A → Prop)
    (collision : V → Prop) (bad : V → List A → Prop)

def fault (view : View) (v : V) :=
  collision v ∨ ∃ x, attempt v = some x ∧ works x ∧ ¬ ok x (read view v).1

theorem locate_failure (n : ℕ) (view : View) (v : V)
    (cover : ∀ xs : List A, xs.length = n → bad v xs → ∃ j < xs.length,
      collision (visitAfter back v (xs.take j)) ∨ StageFails attempt back works ok v xs j)
    (hb : bad v (scan back read view n v).1) :
    ∃ i : Fin n, fault read attempt works ok collision view (atStep back read view v i) := by
  obtain ⟨j, hj, h⟩ := cover _ (size back read view n v) hb
  rw [size] at hj
  refine ⟨⟨j, hj⟩, ?_⟩
  obtain ⟨state, response⟩ := answers back read view n j v hj
  change fault read attempt works ok collision view (atStep back read view v j)
  rcases h with h | ⟨x, a, hs, ha, hw, hwrong⟩
  · exact Or.inl (state ▸ h)
  · have ha' := Option.some.inj (ha.symm.trans response)
    exact Or.inr ⟨x, by rwa [← state], hw, by rwa [← ha']⟩

theorem loss (n : ℕ) (law : PMF Tape) (start : Tape → V) (view : Tape → View)
    (global : Set Tape) (budget : Fin n → ℝ≥0∞)
    (cover : ∀ t ∈ law.support, t ∉ global → ∀ xs : List A, xs.length = n →
      bad (start t) xs → ∃ j < xs.length,
      collision (visitAfter back (start t) (xs.take j)) ∨
      StageFails attempt back works ok (start t) xs j)
    (localBound : ∀ i : Fin n, law.toOuterMeasure {t | t ∉ global ∧
      fault read attempt works ok collision (view t)
        (atStep back read (view t) (start t) i)} ≤ budget i) :
    law.toOuterMeasure {t | bad (start t) (scan back read (view t) n (start t)).1} ≤
      law.toOuterMeasure global + ∑ i, budget i := by
  let E (i : Fin n) := {t | t ∉ global ∧ fault read attempt works ok collision (view t)
        (atStep back read (view t) (start t) i)}
  rw [← PMF.toOuterMeasure_apply_inter_support]
  have incl : {t | bad (start t) (scan back read (view t) n (start t)).1} ∩ law.support
      ⊆ global ∪ ⋃ i, E i := by
    rintro t ⟨ht, hs⟩
    by_cases g : t ∈ global
    · exact Or.inl g
    obtain ⟨i, h⟩ := locate_failure back read attempt works ok collision bad n (view t)
      (start t) (cover t hs g) ht
    exact Or.inr (Set.mem_iUnion.mpr ⟨i, g, h⟩)
  calc
    _ ≤ law.toOuterMeasure (global ∪ ⋃ i, E i) := MeasureTheory.measure_mono incl
    _ ≤ _ := (MeasureTheory.measure_union_le _ _).trans
      (add_le_add le_rfl ((MeasureTheory.measure_iUnion_fintype_le _ E).trans
        (Finset.sum_le_sum fun i _ => localBound i)))

end ProtogaLattice.Research.TwoAccumulator.LocalWalk
