import ProtogaLattice.Proofs.IVC.Scheme.AdaptiveChoice

/-! # Adaptive choice after setup -/

namespace ProtogaLattice.Claims.IVC

open ProtogaLattice.Protocols.IVC

open Finset in
/-- A common failure bound for each setup and selection also bounds the joint experiment.
The two outer coordinates are the setup and chooser tapes. The inner tape is independent. -/
theorem adaptive_choice {Setup Coins Tape Choice : Type*}
    (setups : Finset Setup) (coins : Finset Coins) (tapes : Finset Tape)
    (choose : Setup → Coins → Choice) (bad : Setup → Choice → Tape → Prop)
    [∀ s c, DecidablePred (bad s c)] (ε : ℝ)
    (pointwise : ∀ s ∈ setups, ∀ c ∈ coins,
      ((tapes.filter (bad s (choose s c))).card : ℝ) ≤ ε * tapes.card) :
    ((((setups ×ˢ coins) ×ˢ tapes).filter
      (fun p => bad p.1.1 (choose p.1.1 p.1.2) p.2)).card : ℝ) ≤
        ε * (setups.card * coins.card * tapes.card) :=
  adaptive_choice_bound setups coins tapes choose bad ε pointwise

end ProtogaLattice.Claims.IVC
