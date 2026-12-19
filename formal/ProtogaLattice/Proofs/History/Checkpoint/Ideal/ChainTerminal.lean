import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainInvariant

/-! # From accepted original claims to valid terminal extractions along the same adaptive path -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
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
open HistoryChainSoundness

variable (key : KeyInput) (c : Limits) (start : Stage key) (t : Tapes c.cap) (p : World)
local notation "seed" => List.ofFn key.seed
local notation "stages" => before key c start t
local notation "run" => walk key c start t

def Disagree := ∃ i, Mismatch key (stages i) i p
def Timeout := ∃ i, Overrun key c (stages i) i p (t i)
def DigestHit := ∃ i, Collision key c (stages i) i p (t i)
def Lost := ∃ i, Dropped key c.slack c.inner c.outer c.guarded c.draws c.cap
    (submissions key (stages) i) p (t i)

theorem no_disagree : ¬Disagree key c start t CheckpointDeployedWorld.world := by
  rintro ⟨i,bad⟩
  exact pinned_check key _ i bad

theorem walk_claim (d : ℕ) :
    (stateAt key (run d) p).2.1 = (stateAt key start p).2.1 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [walk]
    exact (step_claim key c _ _ p _).trans ih

theorem walk_good (initialOK : Invariant 64 (stateAt key start p))
    (checked : ¬Disagree key c start t p) (within : ¬Timeout key c start t p)
    (same : ¬DigestHit key c start t p) (found : ¬Lost key c start t p)
    (d : ℕ) (bound : d ≤ 64) : Invariant (64-d) (stateAt key (run d) p) := by
  induction d with
  | zero => exact initialOK
  | succ d ih =>
    have atStage : stages (index d) = run d := by
      unfold before index
      exact congrArg (run) (show 63 - (63-d) = d by omega)
    have prev : Invariant ((index d).val+1) (stateAt key (stages (index d)) p) := by
      rw [atStage,show (index d).val + 1 = 64-d by simp only [index]; omega]
      exact ih (by omega)
    have ok := step_good key c _ (index d) p (t (index d)) prev
      (fun h => checked ⟨_,h⟩) (fun h => within ⟨_,h⟩) (fun h => same ⟨_,h⟩) (fun h => found ⟨_,h⟩)
    rw [atStage] at ok
    rw [walk,show 64-(d+1) = (index d).val by simp only [index]; omega]
    exact ok

variable (A : CheckpointClearHistory.Producer key)
local notation "first" => CheckpointClearHistory.start key A
local notation "claim" => CheckpointClearHistory.original key A p
local notation "final" => stateAt key (walk key c (first) t 64) p

def Finished :=
  ∃ e, (final).2.2 = .done e ∧ Reached key.app seed (claim) (.done e) ∧
    e.Valid key.lane.scheme (key.app.relation seed) (claim)

attribute [local irreducible] walk

theorem terminal (ok : clearAccepts key.app seed (claim))
    (checked : ¬Disagree key c (first) t p) (within : ¬Timeout key c (first) t p)
    (same : ¬DigestHit key c (first) t p) (found : ¬Lost key c (first) t p) :
    Finished key c t p A := by
  have size := ClearVerifierDepth.accepted_steps key.app seed _ ok
  have init := HistoryChainSoundness.initial ⟨key,claim⟩ size ok
  have initialEq := CheckpointClearHistory.start_value key A p
  rw [← initialEq] at init
  have good := walk_good key c (first) t p init checked within same found 64 le_rfl
  have orig : (final).2.1 = claim := (walk_claim key c (first) t p 64).trans
    (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj initialEq).2))
  obtain ⟨reach,valid⟩ := good
  cases h : (final).2.2 with
  | done e =>
    rw [h,orig] at reach valid
    exact ⟨e,h,reach,valid⟩
  | fold j z0 zi ws f =>
    rw [h] at valid
    exact (Nat.not_succ_le_zero 0 (valid.1.trans valid.2.1)).elim

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
