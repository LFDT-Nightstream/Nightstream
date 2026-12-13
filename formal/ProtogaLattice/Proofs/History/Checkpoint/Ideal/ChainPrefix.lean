import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SharedTape
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Budget
import ProtogaLattice.Proofs.History.Checkpoint.Replay.SharedProbe

/-! # Prefix coverage for successive pending packets in one forward computation -/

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

variable {X Y : Type}

open CheckpointReplayCache (initialCalls)

def logKeys : List (Block × Block) → List (Block × Block) → List VisitKey
  | [],_ => []
  | (x,y)::rest,h => (x,h) :: logKeys rest ((x,y)::h)

theorem log_prefix (xs ys : List (Block × Block)) (le : xs <+: ys) (h : List (Block × Block)) :
    logKeys xs h <+: logKeys ys h := by
  obtain ⟨tail,rfl⟩ := le
  induction xs generalizing h with
  | nil => exact List.nil_prefix
  | cons x xs ih =>
    obtain ⟨x,y⟩ := x
    obtain ⟨extra,eq⟩ := ih ((x,y)::h)
    exact ⟨extra,congrArg ((x,h) :: ·) eq⟩

theorem log_keys (p : World) (P : OracleComp PermSpec X) (h : List (Block × Block)) :
    batchKeys p P h = logKeys ((CheckpointPairOracle.lower (forward P)).trace p) h := by
  induction P using OracleComp.inductionOn generalizing h with
  | pure => rfl
  | query_bind x next ih => exact congrArg ((x,h) :: ·) (ih (p x) ((x,p x)::h))

theorem keys_map (p : World) (P : OracleComp PermSpec X) (g : X → Y)
    (h : List (Block × Block)) : batchKeys p (g <$> P) h = batchKeys p P h := by
  induction P using OracleComp.inductionOn generalizing h with
  | pure => rfl
  | query_bind x next ih =>
    rw [map_bind]
    exact congrArg ((x,h) :: ·) (ih (p x) ((x,p x)::h))

variable (key : KeyInput)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
local notation "low" => simulateQ (lower a seed)

def pending (stage : Stage key) : Batch a seed :=
  (fun r _ => r) <$> submit key stage

def atFold (stage : Stage key) (i : Fin 64) := projection a seed (pending key stage) i

theorem pending_budget (stage : Stage key) (S : ℕ) (budget : MixedBound stage S) :
    MixedBound (pending key stage) S :=
  (mapBudget _ _ _).mpr (CheckpointReachedBudget.submitted key stage S budget)

theorem pending_keys (stage : Stage key) (p : World) :
    batchKeys p (low (pending key stage)) [] = batchKeys p (low stage) [] := by
  simp only [pending,submit,CheckpointPhysicalPacket.producer,CheckpointReachedPair.packet,simulateQ_map,keys_map]

variable (stages : Fin 64 → Stage key)
def Extends := ∀ i (p : World),
  (initialCalls key (stages i)).trace p <+: (initialCalls key (stages 0)).trace p

def submissions (i : Fin 64) := atFold key (stages i) i

theorem packet_coverage (extendsPath : Extends key stages)
    (ops : File a seed → Exec.Transcript) (site : EligibleSite a seed ops) (p : World) (i : Fin 64) :
    stageKeys a seed (submissions key stages i) ops p ⊆ (batchKeys p (low (stages 0)) []).toFinset ∪
      (projectedKey a seed (pending key (stages i)) ops p i).toFinset := by
  refine (batch_cover a seed (pending key (stages i)) ops site p i).trans ?_
  apply union_subset_union _ (Subset.refl _)
  rw [pending_keys,log_keys,log_keys]
  intro x hx
  exact List.mem_toFinset.mpr ((log_prefix _ _ (extendsPath i p) []).subset (List.mem_toFinset.mp hx))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
