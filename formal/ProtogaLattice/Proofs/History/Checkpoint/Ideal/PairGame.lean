import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicMachines

/-! # Winning by emitting the canonical running and fresh witnesses for the simulated row -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
open SeededRecursiveUpdate (Seed)

def pairWin (e : CheckedEntry) (bits : List Bool) : Prop :=
  ∃ row pair, e.2.2.1 = some row ∧
    (openingEncoding (n := 2^19)).decode bits = some (.inl pair) ∧
    (e.1.relation e.2.1).running row.1.folds row.1.running pair.1 ∧
    (e.1.relation e.2.1).fresh row.1.fresh pair.2

variable {b : ℕ} (F : Family b)

noncomputable def idealAcceptance :=
  𝔼 z : Seed, 𝔼 t : Word b, 𝔼 p : World,
    indicator ((result (F z t).2 (environment (F z t).1 (List.ofFn z) p)).isSome = true)

theorem ideal_acceptance : idealAcceptance F = average F acceptedMass := rfl

variable (slack m n N k cap h : ℕ)
local notation "T" => FiniteTrial b cap (limit N m) h
local notation "play" => finiteRun F slack m n N k cap h

def winsTrial (x : T) (bits : List Bool) : Prop :=
  ∃ e, play x = some e ∧ pairWin e bits

noncomputable def pairChance (out : T → List Bool) :=
  𝔼 x : T, indicator (winsTrial F slack m n N k cap h x (out x))

theorem abort_loses (x : T) (aborted : play x = none) (bits : List Bool) :
    ¬winsTrial F slack m n N k cap h x bits := by
  rintro ⟨e,got,_⟩
  rw [aborted] at got
  contradiction

theorem win_original (budget : Guarded F N) (x : T) (bits : List Bool)
    (won : winsTrial F slack m n N k cap h x bits) :
    ∃ p : World, ∃ row pair,
      result (F x.1 x.2.1).2 (environment (F x.1 x.2.1).1 (List.ofFn x.1) p) = some row ∧
      (openingEncoding (n := 2^19)).decode bits = some (.inl pair) ∧
      ValidPair (F x.1 x.2.1).1 (List.ofFn x.1) row.1 pair := by
  obtain ⟨e,got,ok⟩ := won
  obtain ⟨p,rfl⟩ := (finite_real F slack m n N k cap h budget x e got).2.2
  exact ⟨p,ok⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
