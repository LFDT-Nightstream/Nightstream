import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Probability.ProbabilityMassFunction.Constructions
import Mathlib.RingTheory.AdjoinRoot
import ProtogaLattice.Spec.Parameters.Modulus

/-! # Module-SIS experiment shared with Paper 2, Definition 10.1 and Theorem 10.2
-/

namespace ProtogaLattice.Params.ModuleSISGame

open scoped ENNReal

abbrev Input := Fin (2^19) → Fin 17 → Fin 64 → ZMod v1Modulus
abbrev Witness := Fin (2^19) → Fin 64 → ℤ
abbrev Oracle := Input → PMF (Option Witness)

noncomputable abbrev polynomial (v : Fin 64 → ZMod v1Modulus) :=
  Fintype.linearCombination (ZMod v1Modulus) (fun i : Fin 64 =>
    AdjoinRoot.root (Polynomial.X ^ 64 + 1 : Polynomial (ZMod v1Modulus)) ^ (i : ℕ)) v

def solution (a : Input) (z : Witness) : Prop :=
  z ≠ 0 ∧ (∀ k, ∑ i, polynomial (fun j => (z i j : ZMod v1Modulus)) * polynomial (a i k) = 0) ∧
    Real.sqrt (∑ i, ∑ j, z i j ^ 2 : ℤ) ≤ Real.sqrt (2^73)

def Uniform (ν : PMF Input) : Prop := ∀ a, ν a = (Fintype.card Input : ℝ≥0∞)⁻¹

noncomputable def event {D T : Type} (ν : PMF D) (o : D → PMF (Option T)) (wins : D → T → Prop) : ℝ :=
  ((ν.bind fun a => (o a).map (⟨a, ·⟩ : _ → Σ _ : D, Option T)).toOuterMeasure
    {pair | ∃ z ∈ pair.2, wins pair.1 z}).toReal

noncomputable abbrev success (ν : PMF Input) (o : Oracle) := event ν o solution

theorem reduction_modulus : let n : ℝ := ((64 * 17 : ℕ) : ℝ)
    256 * Real.sqrt (2^73) * Real.sqrt (n * Real.logb 2 n) ≤ (v1Modulus : ℝ) := by
  change 256 * Real.sqrt (2^73) * Real.sqrt (1088 * Real.logb 2 1088) ≤ _
  have hlog : Real.logb 2 1088 ≤ 11 := calc
    _ ≤ Real.logb 2 (2^11) := Real.logb_le_logb_of_le (by norm_num) (by norm_num) (by norm_num)
    _ = _ := by rw [Real.logb_pow]; norm_num [Real.logb_self_eq_one]
  have hnorm : Real.sqrt (2^73) ≤ 2^37 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have hdim : Real.sqrt (1088 * Real.logb 2 1088) ≤ 128 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
  calc
    _ ≤ (256 : ℝ) * (2^37) * 128 := by gcongr
    _ ≤ _ := by norm_num [v1Modulus]

end ProtogaLattice.Params.ModuleSISGame
