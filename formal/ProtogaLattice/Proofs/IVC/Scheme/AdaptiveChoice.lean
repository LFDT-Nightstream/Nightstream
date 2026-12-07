import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# Averaging security bounds after setup-dependent choice

HyperNova, Definition 7. The chooser reads the sampled public parameters, chooses the statement
and auxiliary state, and passes both to the prover. A conditional bound must hold for that state.
-/

namespace ProtogaLattice.Protocols.IVC

open Finset ProtogaLattice.RoK

/-- A common failure bound for each setup and selection also bounds the joint experiment.
The two outer coordinates are the setup and chooser tapes. The inner tape is independent. -/
theorem adaptive_choice_bound {Setup Coins Tape Choice : Type*}
    (setups : Finset Setup) (coins : Finset Coins) (tapes : Finset Tape)
    (choose : Setup → Coins → Choice) (bad : Setup → Choice → Tape → Prop)
    [∀ s c, DecidablePred (bad s c)] (ε : ℝ)
    (pointwise : ∀ s ∈ setups, ∀ c ∈ coins,
      ((tapes.filter (bad s (choose s c))).card : ℝ) ≤ ε * tapes.card) :
    ((((setups ×ˢ coins) ×ˢ tapes).filter
      (fun p => bad p.1.1 (choose p.1.1 p.1.2) p.2)).card : ℝ) ≤
        ε * (setups.card * coins.card * tapes.card) := by
  rw [card_filter_product, Nat.cast_sum]
  calc
    _ ≤ ∑ _ ∈ setups ×ˢ coins, ε * (tapes.card : ℝ) :=
      sum_le_sum fun p hp => pointwise p.1 (mem_product.mp hp).1 p.2 (mem_product.mp hp).2
    _ = _ := by simp [card_product]; ring

end ProtogaLattice.Protocols.IVC
