import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialCursor

/-! # Agreement on one bounded forward trace fixes the original row and the capped return -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
attribute [local irreducible] result streamReturn singleTape
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)

private theorem run_same {X Y Z : Type} (P : RoK.OracleComp X Y Z) (p q : X → Y)
    (same : P.trace p = P.trace q) : P.run p = P.run q := by
  induction P with
  | pure => rfl
  | query x f ih =>
    rw [RoK.OracleComp.trace,RoK.OracleComp.trace,List.cons.injEq,Prod.mk.injEq] at same
    rw [RoK.OracleComp.run,RoK.OracleComp.run,same.1.2]
    exact ih _ (same.1.2 ▸ same.2)

variable {b : ℕ} (t : Word b) (p q : World)

noncomputable def publicPlan :=
  CheckpointPairProgram.run a seed A slack m (firstCoins slack m t)

local notation "bits" => firstCoins slack m t
local notation "P" => publicPlan a seed A slack m t

theorem trace_determines (agree : RoK.Agrees q ((P).trace p)) :
    result A (environment a seed q) = result A (environment a seed p) ∧
    singleTape a seed A slack m n N k q b t = singleTape a seed A slack m n N k p b t := by
  have same : observe a seed A slack m (q,bits) = observe a seed A slack m (p,bits) :=
    congrArg (Prod.mk bits) (record_agrees P p q agree)
  have used := retries_agree (Plan.pair a seed A slack m bits) p q (by rw [Plan.erase_pair]; exact agree)
  rw [Plan.retries_pair,Plan.retries_pair] at used
  have count : pairDraws a seed A slack m (q,bits) = pairDraws a seed A slack m (p,bits) := used
  constructor
  · rw [← forward_result,← forward_result]
    exact run_same _ _ _ (checked_log a seed A slack m _ _ same)
  · rw [cursor,cursor]
    dsimp only
    rw [logged_return a seed A slack m n N k _ _ same,count]

theorem plan_size (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ((P).trace p).length ≤ limit N m :=
  CheckpointPairCalls.run_bound a seed A N p slack m bits budget

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
