import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaFixed
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantReference

/-! # A pinned one-step acceptance has negligible uniform mass and never yields a capped report -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open Lazy.Recursive Lazy.Recursive.Private LaneCost
open CheckpointBlockChosen (Row)
open CheckpointGamma (E)
attribute [local irreducible] result drive capped replayLoss predictionFee
set_option maxRecDepth 4096

variable (key : KeyInput) (stage : Stage key) (i : Fin 64)
local notation "pinned" => CheckpointDeployedWorld.world

theorem stationary_row (same : Stationary key stage)
    (ok : (result (atFold key stage i) (environment key.app (List.ofFn key.seed) pinned)).isSome) :
    ∃ r, CheckpointFixedRow.Returns key.app (List.ofFn key.seed) (atFold key stage i) r := by
  obtain ⟨r,hit⟩ := Option.isSome_iff_exists.mp ok
  rw [original_result] at hit
  have sent := ((verified_row key.app (List.ofFn key.seed) pinned (atFold key stage i) r).mp hit).1
  refine ⟨r,fun p => ?_⟩
  rw [candidate_value,CheckpointReplayCache.initial_value,same p]
  rw [candidate_value,CheckpointReplayCache.initial_value] at sent
  exact sent

variable (salt : Fin 32 → UInt8) (z : Fin 4 → Fin Q) (c : Profile) (t : Tapes c.width)
local notation "K" => exampleKey salt
local notation "A" => exampleFile salt z
local notation "step" => stages K c (root K A) t 0
local notation "app₀" => KeyInput.app K
local notation "seed₀" => List.ofFn (KeyInput.seed K)

noncomputable def referenceRow : Producer app₀ seed₀ := atFold K (step) 0

local notation "row" => referenceRow salt z c t

theorem reference_fixed :
    ∃ r, CheckpointFixedRow.Returns app₀ seed₀ row r :=
  stationary_row K (step) 0 (stationary_stages K c A t (example_constant salt z) 0)
    (one_checked K A c t (example_accept salt z pinned) rfl)

theorem reference_guard :
    MixedBound (CheckpointPermutation.guard app₀ seed₀ (verified app₀ seed₀ row)) (2^20) :=
  projection_budget app₀ seed₀ _ 978961 (pending_budget K (step) _
    (stages_budget K c _ t 0 (root_budget K A 0 (Private.example_bound salt z)) (by decide +kernel) 0)) 0

attribute [local irreducible] Finset.expect

theorem stationary_mass (a : Application) (seed : List UInt8) (B : Producer a seed)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed B)) (2^20))
    (same : ∃ r, CheckpointFixedRow.Returns a seed B r) :
    (𝔼 p : World, indicator (result B (environment a seed p)).isSome) < 1/2^100 := by
  obtain ⟨r,fixed⟩ := same
  exact lt_of_le_of_lt (fixed_mass a seed B 16 (2^142) r fixed (2^20) budget
    (by decide +kernel)) fixed_margin

theorem reference_mass :
    (result row (environment app₀ seed₀ pinned)).isSome ∧
    (𝔼 p : World, indicator (result row (environment app₀ seed₀ p)).isSome) < 1/2^100 :=
  ⟨one_checked K A c t (example_accept salt z pinned) rfl,
    stationary_mass app₀ seed₀ row (reference_guard salt z c t) (reference_fixed salt z c t)⟩

theorem reference_empty (slack m n L : ℕ) (ys : Retry.Tape E n) (b : Bits slack m) (p : World) :
    (capped app₀ seed₀ row slack m n L ys b).run p = none := by
  obtain ⟨r,fixed⟩ := reference_fixed salt z c t
  exact fixed_empty app₀ seed₀ row slack m n r fixed L ys b p

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
