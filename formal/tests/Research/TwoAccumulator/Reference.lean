import tests.Research.TwoAccumulator.ReverseStages

/-! # One-fold reference distributions under HyperNova Assumption 1 -/

namespace ProtogaLattice.Research.TwoAccumulator.LocalWalk
open ProtogaLattice.Research.TwoAccumulator.ReverseStages
open scoped BigOperators ENNReal

variable {V A X Tape : Type} (attempt : V → Option X) (works : X → Prop) (ok : X → A → Prop)
  (law : PMF Tape) (v : Tape → V)

abbrev projected : NifsAdversary X := ⟨Tape, law, fun t => attempt (v t)⟩

noncomputable def reference (ext : NifsExtractor A (projected attempt law v)) : PMF (Tape × A) :=
  ext.law.map (fun draw => (draw.1, ext.run draw.1 draw.2))

theorem preserves_original (ext : NifsExtractor A (projected attempt law v)) :
    (reference attempt law v ext).map Prod.fst = law := by
  rw [reference, PMF.map_comp, NifsExtractor.law, PMF.map_bind]
  conv_rhs => rw [← PMF.bind_pure law]
  congr 1
  funext t
  rw [PMF.map_comp]
  exact PMF.map_const _ _

variable {Admitted : NifsAdversary X → Prop}
    {Efficient : (a : NifsAdversary X) → NifsExtractor A a → Prop}
    {error : NifsAdversary X → ℝ}

theorem reference_from_a1 (a1 : Assumption1 works ok Admitted Efficient error)
    (projectedOK : Admitted (projected attempt law v)) (global : Set Tape) :
    ∃ ext : NifsExtractor A (projected attempt law v),
      Efficient _ ext ∧ (reference attempt law v ext).map Prod.fst = law ∧
      ((reference attempt law v ext).toOuterMeasure
        {p | ∃ x, (p.1 ∉ global ∧ attempt (v p.1) = some x ∧ works x) ∧ ¬ ok x p.2}).toReal
        ≤ error (projected attempt law v) := by
  obtain ⟨ext, efficient, loss⟩ := a1 _ projectedOK
  refine ⟨ext, efficient, preserves_original attempt law v ext, ?_⟩
  rw [reference, PMF.toOuterMeasure_map_apply]
  refine le_trans (ENNReal.toReal_mono (event_ne_top _ _) (MeasureTheory.measure_mono ?_)) loss
  rintro draw ⟨x, ⟨_, hx, valid⟩, bad⟩
  exact ⟨x, hx, valid, bad⟩

end ProtogaLattice.Research.TwoAccumulator.LocalWalk
