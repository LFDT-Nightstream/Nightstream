import ProtogaLattice.Proofs.Compression.Akita.Digits.Rounds
import ProtogaLattice.Proofs.Compression.Akita.StageOne.Soundness

/-!
# Uniform soundness of the Akita root digit-range check

Akita d50f700, `stages/stage1.rs::verify`. The table is fixed before the equality
point is drawn in native sampler order and rotated into physical coordinate order. Each prover message precedes its own
uniform field challenge. The terminal oracle evaluates the image table of those digits.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaDigitGame

open CompressedArgument Compression Compression.Game Compression.Lib AkitaDigitRange AkitaDigitRounds AkitaStageOne
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def game (n : ℕ) (digits : ℕ → E) : Game (List E × E) :=
  .draw (Fin n → E) (Finset.univ.filter fun tau =>
    mle (equalityPoint (List.ofFn tau)) (fun i => leaf (image (digits i))) = 0) fun tau =>
    AkitaFactored.game 4 (honest (image ∘ digits) (equalityPoint (List.ofFn tau))) (equalityPoint (List.ofFn tau)) [] 0

theorem avoids (n : ℕ) (digits : ℕ → E) :
    (game n digits).Avoids (fun out => out.2 ≠ terminal (image ∘ digits) out.1) := by
  intro tau outside
  apply AkitaFactored.avoids _ _ _ _ _ (models (image ∘ digits) (equalityPoint (List.ofFn tau)))
  rw [initial]
  exact Ne.symm (by simpa [Function.comp_apply] using outside)

theorem cost (n : ℕ) (digits : ℕ → E) (invalid : ∃ j < 2^n, ¬ Balanced (digits j)) :
    (game n digits).CostLe (5 * n / (Params.v1Modulus : ℝ)^2) := by
  refine ⟨n * (4 / (Params.v1Modulus : ℝ)^2), ?_, ?_⟩
  · have bound := AkitaStageOneSoundness.rotated_initial_loss digits invalid
    unfold density at bound
    linarith only [show (n : ℝ) / (Params.v1Modulus : ℝ)^2 + n * (4 / (Params.v1Modulus : ℝ)^2) =
      5 * n / (Params.v1Modulus : ℝ)^2 by ring, bound]
  · intro tau
    simpa only [equalityPoint_length,List.length_ofFn,E,Fq2.card,Nat.cast_pow,Nat.cast_ofNat] using
      AkitaFactored.cost _ _ _ _ 0 (models (image ∘ digits) (equalityPoint (List.ofFn tau)))

theorem uniform_sound (n : ℕ) (digits : ℕ → E) (invalid : ∃ j < 2^n, ¬ Balanced (digits j))
    (s : Strategy (List E × E)) :
    prob s (game n digits) (fun out => out.2 = terminal (image ∘ digits) out.1) ≤
      5 * n / (Params.v1Modulus : ℝ)^2 := by
  simpa only [ne_eq,not_not] using prob_not_le s _ _ _ (avoids n digits) (cost n digits invalid)

theorem registered_loss (row : ℕ × ℕ) (g : AkitaRingSwitch.Shape) (selected : AkitaRingSwitch.shape row = some g)
    (digits : ℕ → E) (invalid : ∃ j < 2^g.tau0Vars, ¬ Balanced (digits j)) (s : Strategy (List E × E)) :
    prob s (game g.tau0Vars digits) (fun out => out.2 = terminal (image ∘ digits) out.1) ≤
      145 / (Params.v1Modulus : ℝ)^2 := by
  apply (uniform_sound g.tau0Vars digits invalid s).trans
  apply div_le_div_of_nonneg_right _ (by positivity)
  have dims := congrArg Prod.fst (AkitaRingSwitch.registered_dimensions row g selected)
  change g.tau0Vars = (if row = (30,30) then 29 else 28) at dims
  rw [dims]
  split <;> norm_num

end ProtogaLattice.Exec.IVC.Lane.AkitaDigitGame
