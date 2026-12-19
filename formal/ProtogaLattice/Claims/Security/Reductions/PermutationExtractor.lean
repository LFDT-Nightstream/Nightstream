import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairProfiles

/-! # A machine emitting both predecessor witnesses for the same simulated row -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
open Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Ideal.Byte Ideal.Byte.Lazy Ideal.Byte.Lazy.Delivery CheckpointBlockWork
open CheckpointBlockChosen (World)
open SeededRecursiveUpdate (Seed)
set_option maxRecDepth 4096

variable {b : ℕ} (F : Delivery.Family b) (s : ReplaySize)

theorem permutation_extractor_acceptance :
    (𝔼 z : Seed, 𝔼 t : Lazy.Word b, 𝔼 p : World, indicator
      ((Ideal.Byte.result (F z t).2 (environment (F z t).1 (List.ofFn z) p)).isSome = true)) =
    average F acceptedMass :=
  Ideal.Byte.Lazy.Delivery.ideal_acceptance F

theorem permutation_extractor_game (out : s.Input b → List Bool) :
    s.success F out = 𝔼 x : s.Input b, indicator (∃ e,
      finiteRun F 16 s.attempts s.attempts (2^20) 4 s.cap 4 x = some e ∧
        pairWin e (out x)) :=
  Ideal.Byte.Lazy.Delivery.success_event F s out

theorem permutation_extractor_original (budget : ProducerBound F 978961)
    (out : s.Input b → List Bool) (pos : 0 < s.success F out) :
    ∃ x : s.Input b, ∃ p : World, ∃ row pair,
      Ideal.Byte.result (F x.1 x.2.1).2 (environment (F x.1 x.2.1).1 (List.ofFn x.1) p) = some row ∧
      (openingEncoding (n := 2^19)).decode (out x) = some (.inl pair) ∧
      ValidPair (F x.1 x.2.1).1 (List.ofFn x.1) row.1 pair :=
  Ideal.Byte.Lazy.Delivery.success_original F s budget out pos

theorem permutation_extractor_machine {p : Charge} {ε δ : ℝ}
    (budget : ∀ z t, MixedBound (F z t).2 978961)
    (machine : ObservedMachine (τ := s.Input b) p rawTrial (s.output F))
    (sis : BitBound (readerProfile (reportCost p) kernelReader)
      (kernelChance (b := b) (cap := s.cap) (J := s.calls) (h := 4)) ε)
    (hash : BitBound (readerProfile (reportCost p) digestReader)
      (digestChance F 16 s.attempts s.attempts (2^20) 4 s.cap 4) δ) :
    ∃ out : s.Input b → List Bool, Nonempty (ObservedMachine (pairCost p) rawTrial out) ∧
      idealAcceptance F - s.loss - ε - δ ≤ s.success F out :=
  Ideal.Byte.Lazy.Delivery.pair_machine F s budget machine sis hash

end ProtogaLattice.Claims.Security
