import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalLaw
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalWalk
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainAccount

/-! # Joint miss probability with one private simulation per reached stage -/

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

noncomputable def total (c : Profile) :=
  sharedLoss 16 c.retries c.retries budget 4 c.bits + 64 * samplingCost c

variable (key : KeyInput) (c : Profile) (start : Stage key)
local notation "path" => stages key c start
local notation "dropAt" => fun (t : Tapes c.width) i => Miss c key (path t i) i

def Lost (t : Tapes c.width) (p : World) := ∃ i, (dropAt) t i p (t i)

theorem joint_bound (bound : MixedBound start 853654) :
    idealRate (Lost key c start) ≤ total c := by
  have stageBound (t) := stages_budget key c start t _ bound (by decide +kernel)
  let cost := fun t i => tapeMiss key.app (List.ofFn key.seed) (atFold key (path t i) i)
    16 c.retries c.retries budget 4 c.bits + samplingCost c
  have row (i : Fin 64) :
      (𝔼 t, 𝔼 p, indicator ((dropAt) t i p (t i))) ≤ 𝔼 t, cost t i := by
    let g := fun t u => 𝔼 p, indicator ((dropAt) t i p u)
    have stable (t : Tapes c.width) (u v : Word c.width) : g (Function.update t i u) v = g t v := by
      simp only [g,drive_fresh key c start t i u]
    refine (resample_coordinate i g stable).le.trans ?_
    exact expect_le_expect fun t _ => per_row key c _ i (stageBound t i)
  have all : (𝔼 t, ∑ i, cost t i) ≤ total c := by
    apply expect_le univ_nonempty
    intro t _
    unfold cost total
    rw [sum_add_distrib,sum_const,nsmul_eq_mul,card_univ,Fintype.card_fin]
    exact add_le_add (path_sum key _ (drive_nested key c start t) 978961 (stageBound t)
      16 c.retries c.retries 4 c.bits (by decide +kernel)) (by norm_num)
  rw [expect_sum_comm] at all
  refine le_trans ?_ ((sum_le_sum fun i _ => row i).trans all)
  rw [← expect_sum_comm]
  apply expect_le_expect
  intro t _
  rw [← expect_sum_comm]
  apply expect_le_expect
  intro p _
  have pos (P : Prop) : 0 ≤ indicator P := by unfold indicator; split <;> norm_num
  by_cases miss : Lost key c start t p
  · obtain ⟨i,h⟩ := miss
    refine le_trans ?_ (single_le_sum (fun _ _ => pos _) (mem_univ i))
    rw [indicator,ite_eq_left (show Lost key c start t p from ⟨i,h⟩),indicator,ite_eq_left h]
  · rw [indicator,ite_eq_right miss]
    exact sum_nonneg fun _ _ => pos _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
