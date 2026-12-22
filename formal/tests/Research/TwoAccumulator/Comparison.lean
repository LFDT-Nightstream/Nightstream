import tests.Research.TwoAccumulator.Walk

/-! # Comparing the local reader with one reference answer per stage -/

namespace ProtogaLattice.Research.TwoAccumulator.LocalWalk
open ProtogaLattice.Research.TwoAccumulator.ReverseStages
open scoped BigOperators ENNReal

variable {V A X Tape View : Type}
  (back : V → A → V) (read : View → V → A × ℕ)
  (attempt : V → Option X) (works : X → Prop) (ok : X → A → Prop)
  (collision : V → Prop) (bad : V → List A → Prop)

noncomputable def compareStage (localTape : PMF Tape) (v : Tape → V) (view : Tape → View)
    (global : Set Tape) (opens : X → A → Prop) (ref : PMF (Tape × A)) : ℝ≥0∞ :=
  let ready (t : Tape) (x : X) := t ∉ global ∧ attempt (v t) = some x ∧ works x
  let obs (t : Tape) := (read (view t) (v t)).1
  localTape.toOuterMeasure {t | t ∉ global ∧ collision (v t)} +
  localTape.toOuterMeasure {t | ∃ x, ready t x ∧ ¬ opens x (obs t)} +
  ref.toOuterMeasure {p | ∃ x, ready p.1 x ∧ ¬ ok x p.2} +
  ref.toOuterMeasure {p | ∃ x, ready p.1 x ∧ opens x (obs p.1) ∧ opens x p.2 ∧ obs p.1 ≠ p.2}

theorem transfer (law : PMF Tape) (v : Tape → V) (view : Tape → View)
    (global : Set Tape) (opens : X → A → Prop) (valid : ∀ x a, ok x a → opens x a)
    (ref : PMF (Tape × A)) (same : ref.map Prod.fst = law) :
    law.toOuterMeasure {t | t ∉ global ∧ fault read attempt works ok collision (view t) (v t)} ≤
      compareStage read attempt works ok collision law v view global opens ref := by
  let ready (t : Tape) (x : X) := t ∉ global ∧ attempt (v t) = some x ∧ works x
  let obs (t : Tape) := (read (view t) (v t)).1
  let H := {t | t ∉ global ∧ collision (v t)}
  let M := {t | ∃ x, ready t x ∧ ¬ opens x (obs t)}
  let F := {p : Tape × A | ∃ x, ready p.1 x ∧ ¬ ok x p.2}
  let C := {p : Tape × A | ∃ x, ready p.1 x ∧ opens x (obs p.1) ∧ opens x p.2 ∧ obs p.1 ≠ p.2}
  let B := {t | t ∉ global ∧ fault read attempt works ok collision (view t) (v t)}
  have incl : Prod.fst ⁻¹' B ⊆ (Prod.fst ⁻¹' H ∪ Prod.fst ⁻¹' M) ∪ F ∪ C := by
    rintro ⟨t, a⟩ ⟨g, h | ⟨x, ha, hs, fail⟩⟩
    · exact Or.inl (Or.inl (Or.inl ⟨g, h⟩))
    have r : ready t x := ⟨g, ha, hs⟩
    by_cases m : opens x (obs t)
    · by_cases good : ok x a
      · refine Or.inr ⟨x, r, m, valid _ _ good, ?_⟩
        intro e
        exact fail (show ok x (obs t) from e.symm ▸ good)
      · exact Or.inl (Or.inr ⟨x, r, good⟩)
    · exact Or.inl (Or.inl (Or.inr ⟨x, r, m⟩))
  have pull (S : Set Tape) :
      ref.toOuterMeasure (Prod.fst ⁻¹' S) = law.toOuterMeasure S := by
    rw [← PMF.toOuterMeasure_map_apply, same]
  change law.toOuterMeasure B ≤ (law.toOuterMeasure H + law.toOuterMeasure M) +
    ref.toOuterMeasure F + ref.toOuterMeasure C
  rw [← pull B, ← pull H, ← pull M]
  exact (MeasureTheory.measure_mono incl).trans ((MeasureTheory.measure_union_le _ _).trans
    (add_le_add ((MeasureTheory.measure_union_le _ _).trans
      (add_le_add (MeasureTheory.measure_union_le _ _) le_rfl)) le_rfl))

theorem closure_by_comparison (n : ℕ) (law : PMF Tape) (start : Tape → V)
    (view : Tape → View) (global : Set Tape) (opens : X → A → Prop)
    (valid : ∀ x a, ok x a → opens x a)
    (ref : Fin n → PMF (Tape × A)) (same : ∀ i, (ref i).map Prod.fst = law)
    (cover : ∀ t ∈ law.support, t ∉ global → ∀ xs : List A, xs.length = n →
      bad (start t) xs → ∃ j < xs.length,
      collision (visitAfter back (start t) (xs.take j)) ∨
      StageFails attempt back works ok (start t) xs j) :
    law.toOuterMeasure {t | bad (start t) (scan back read (view t) n (start t)).1} ≤
      law.toOuterMeasure global + ∑ i : Fin n, compareStage read attempt works ok collision
        law (fun t => atStep back read (view t) (start t) i) view global opens (ref i) := by
  exact loss back read attempt works ok collision bad n law start view global _ cover
    (fun i => transfer read attempt works ok collision law _ view global opens valid _ (same i))

end ProtogaLattice.Research.TwoAccumulator.LocalWalk
