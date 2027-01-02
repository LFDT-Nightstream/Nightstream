import ProtogaLattice.Spec.Folding.TwoSlot.ReverseStages
import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Proofs.Folding.TwoSlot.Uniform

/-! # One-fold reference distributions under HyperNova Assumption 1 -/

namespace ProtogaLattice.Protocols.TwoSlot.LocalWalk
open ProtogaLattice.Protocols.TwoSlot.ReverseStages ProtogaLattice.Protocols.IVC
open scoped BigOperators ENNReal

variable {T : Types} {V Tape : Type} [Fintype Tape] [Nonempty Tape]
  (attempt : V → Option (FoldClaim T)) (v : Tape → V)

abbrev Opening (T : Types) := T.RunningWitness × T.FreshWitness ⊕ T.Break

abbrev projected : NifsAdversary T where
  Tape := Tape
  claim t := attempt (v t)

noncomputable def reference (ext : NifsExtractor (projected attempt v)) : PMF (Tape × Opening T) :=
  (uniform (Tape × ext.Coins)).map fun draw => (draw.1, ext.run draw.1 draw.2)

theorem preserves_original (ext : NifsExtractor (projected attempt v)) :
    (reference attempt v ext).map Prod.fst = uniform Tape := by
  rw [reference, PMF.map_comp]
  exact uniform_fst

variable (S : Scheme T) (R : Relations T) {Admitted : NifsAdversary T → Prop}
    {Efficient : (a : NifsAdversary T) → NifsExtractor a → Prop} {ε : ℝ}

open Classical in
theorem reference_from_a1 (a1 : Assumption1 S R Admitted Efficient ε)
    (projectedOK : Admitted (projected attempt v)) (global : Set Tape) :
    ∃ ext : NifsExtractor (projected attempt v),
      Efficient _ ext ∧ (reference attempt v ext).map Prod.fst = uniform Tape ∧
      ((reference attempt v ext).toOuterMeasure
        {p | ∃ x, (p.1 ∉ global ∧ attempt (v p.1) = some x ∧ x.Accepted S R) ∧
          ¬ x.Extracted R p.2}).toReal ≤ ε := by
  obtain ⟨ext, efficient, loss⟩ := a1 _ projectedOK
  refine ⟨ext, efficient, preserves_original attempt v ext, ?_⟩
  rw [reference, PMF.toOuterMeasure_map_apply]
  refine le_trans (ENNReal.toReal_mono (event_ne_top _ _) (MeasureTheory.measure_mono
    (t := ((ext.failures S R : Finset _) : Set _)) ?_)) ?_
  · rintro draw ⟨x, ⟨_, hx, valid⟩, bad⟩
    simp only [NifsExtractor.failures, Finset.coe_filter, Finset.mem_univ, true_and,
      Set.mem_ofPred_eq]
    exact ⟨x, hx, valid, bad⟩
  · have positive : (0 : ℝ) < Fintype.card (Tape × ext.Coins) := by
      exact_mod_cast Fintype.card_pos
    rw [uniform_measure, ENNReal.toReal_div, ENNReal.toReal_natCast, ENNReal.toReal_natCast,
      div_le_iff₀ positive]
    simpa only [Finset.mem_coe, Finset.filter_univ_mem] using loss

end ProtogaLattice.Protocols.TwoSlot.LocalWalk
