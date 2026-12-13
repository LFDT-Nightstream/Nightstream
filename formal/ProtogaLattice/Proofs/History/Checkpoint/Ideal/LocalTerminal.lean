import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalValidity

/-! # Terminal history on the original claim after 64 observations -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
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
open CheckpointFullOutput
open CheckpointPairFuel (limit)
open HistoryChainSoundness

variable (key : KeyInput) (c : Profile) (start : Stage key) (t : Tapes c.width) (p : World)
local notation "seed" => List.ofFn key.seed
local notation "path" => stages key c start t
local notation "run" => drive key c start t

def Disagree := ∃ i, Mismatch key (path i) i p
def DigestHit := ∃ i, Collision key c (path i) i p (t i)

theorem no_disagree : ¬Disagree key c start t CheckpointDeployedWorld.world := by
  rintro ⟨i,bad⟩
  exact pinned_check key _ i bad

theorem drive_claim (d : ℕ) :
    (stateAt key (run d) p).2.1 = (stateAt key start p).2.1 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [drive]
    exact (next_claim key c _ _ p _).trans ih

theorem drive_good (initialOK : Invariant 64 (stateAt key start p))
    (checked : ¬Disagree key c start t p)
    (same : ¬DigestHit key c start t p) (found : ¬Lost key c start t p)
    (d : ℕ) (bound : d ≤ 64) : Invariant (64-d) (stateAt key (run d) p) := by
  induction d with
  | zero => exact initialOK
  | succ d ih =>
    have atStage : path (index d) = run d := by
      unfold stages index
      exact congrArg (run) (show 63 - (63-d) = d by omega)
    have prev : Invariant ((index d).val+1) (stateAt key (path (index d)) p) := by
      rw [atStage,show (index d).val + 1 = 64-d by simp only [index]; omega]
      exact ih (by omega)
    have ok := next_good key c _ (index d) p (t (index d)) prev
      (fun h => checked ⟨_,h⟩) (fun h => same ⟨_,h⟩) (fun h => found ⟨_,h⟩)
    rw [atStage] at ok
    rw [drive,show 64-(d+1) = (index d).val by simp only [index]; omega]
    exact ok

variable (A : CheckpointClearHistory.Producer key)
local notation "first" => CheckpointClearHistory.start key A
local notation "claim" => CheckpointClearHistory.original key A p
local notation "final" => stateAt key (drive key c (first) t 64) p

def Finished :=
  ∃ e, (final).2.2 = .done e ∧ Reached key.app seed (claim) (.done e) ∧
    e.Valid key.lane.scheme (key.app.relation seed) (claim)

attribute [local irreducible] drive

theorem terminal (ok : clearAccepts key.app seed (claim))
    (checked : ¬Disagree key c (first) t p)
    (same : ¬DigestHit key c (first) t p) (found : ¬Lost key c (first) t p) :
    Finished key c t p A := by
  have size := ClearVerifierDepth.accepted_steps key.app seed _ ok
  have init := HistoryChainSoundness.initial ⟨key,claim⟩ size ok
  have initialEq := CheckpointClearHistory.start_value key A p
  rw [← initialEq] at init
  have good := drive_good key c (first) t p init checked same found 64 le_rfl
  have orig : (final).2.1 = claim := (drive_claim key c (first) t p 64).trans
    (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj initialEq).2))
  obtain ⟨reach,valid⟩ := good
  cases h : (final).2.2 with
  | done e =>
    rw [h,orig] at reach valid
    exact ⟨e,h,reach,valid⟩
  | fold j z0 zi ws f =>
    rw [h] at valid
    exact (Nat.not_succ_le_zero 0 (valid.1.trans valid.2.1)).elim

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
