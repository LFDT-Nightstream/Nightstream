import ProtogaLattice.Proofs.History.Checkpoint.Honest.BeforeFinal
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Unique

/-! # Stability of the final input on completions of a clean honest prefix -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  CheckpointPermutation CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockLeaf RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World checkedProgram escape report selected)
open RoK.PermQuery (answer)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
local notation "M" => forward (checkedProgram a seed A)

noncomputable def finalRow (p : World) := response a seed ps (leafOracle a seed p)
local notation "row" => finalRow a seed ps

noncomputable def finalTarget (p : World) := finalInput a seed (row p).1 p
local notation "target" => finalTarget a seed ps

noncomputable def finalKey (p : World) := visitKey a seed A p (target p)
local notation "keyOf" => finalKey a seed ps

variable (p q : World)
noncomputable abbrev priorRun := absorbProgram (tag a seed) (beforeF a seed (row p).1)
  (RqC.encodeVec (row p).1.proof.F)

theorem stable_proof (logged : ∀ e ∈ (priorRun a seed ps p).trace p, q e.1 = e.2) :
    proof a seed ps (leafOracle a seed p) = proof a seed ps (leafOracle a seed q) := by
  rw [← prepared,← prepared]
  apply congrArg Prod.fst
  apply OracleComp.evalWithAnswerFn_eq_of_forall_mem_runLog
  intro e he
  have incl := draft_prefix a seed ps (leafOracle a seed p) e.1 (List.mem_map_of_mem he)
  exact (CheckpointBlockPrior.earlier_reply (tag a seed) e.1.1 _ incl p q logged e.1.2).symm

theorem stable_target (logged : ∀ e ∈ (priorRun a seed ps p).trace p, q e.1 = e.2) :
    target q = target p := by
  have eq := stable_proof a seed ps p q logged
  refine Eq.trans ?_ (replay_input p (tag a seed) (beforeF a seed (row p).1)
    (RqC.encodeVec (row p).1.proof.F) q logged)
  unfold finalTarget finalInput beforeF alphaAddress finalRow response
  simp only [pack_input]
  dsimp only [pack]
  rw [eq]

attribute [local irreducible] producer result finalRow finalTarget

theorem final_agrees : RoK.Agrees p (keyOf p).2 := by
  unfold finalKey visitKey
  dsimp only
  split
  next s found => exact (inspected (by simp [RoK.Agrees]) found).1
  simp [RoK.Agrees]

theorem successful_row (r : Submission a seed) (ok : result A (environment a seed p) = some r) :
    r = row p := by
  unfold result at ok
  unfold finalRow
  exact row_eq a seed ps (environment a seed p) r ok

end ProtogaLattice.Exec.IVC.HistoryHonest
