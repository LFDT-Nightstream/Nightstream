import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeasuredPool
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeasuredStop

/-! # Stopped evidence recovery with the original execution and all reached private prices -/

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
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ) (r : Prices)
local notation "V" => visited a seed A slack m
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "trial" => measuredDraw a seed A slack m N k r
local notation "rule" => select a seed A slack m
local notation "price" => allowance a seed A slack m r

noncomputable def returnRun (key : VisitKey) (i : Sample slack m) (t : T) :
    Option (ReturnProof a seed) × ℕ :=
  match (R i).bind (fun x => joinForks x x) with
  | some e => (some e,0)
  | none =>
    let found := untilMatch (trial key) (rule key i) n t
    (found.1.bind (joinLog a seed A slack m i),found.2)

theorem return_value (key : VisitKey) (i : Sample slack m) (t : T) :
    (returnRun a seed A slack m n N k r key i t).1 = resume a seed A slack m n N k key i t := by
  unfold returnRun resume prefer second
  cases (R i).bind (fun x => joinForks x x) with
  | some => rfl
  | none =>
    rw [until_eq _ _ _ (draw_value a seed A slack m N k r key)]

noncomputable def originalPrice (i : Sample slack m) :=
  r.start + (r.query * pairCalls a seed A slack m i + r.retry * pairDraws a seed A slack m i)

noncomputable def recover (i : Sample slack m) (t : T) : Option (ReturnProof a seed) × ℕ :=
  let start := originalPrice a seed A slack m r i
  match S i with
  | none => (none,start)
  | some key =>
    let rest := returnRun a seed A slack m n N k r key i t
    (rest.1,start + rest.2)

theorem recover_value (i : Sample slack m) (t : T) :
    (recover a seed A slack m n N k r i t).1 =
      (S i).bind (fun key => resume a seed A slack m n N k key i t) := by
  unfold recover
  dsimp only
  cases S i with
  | none => rfl
  | some key => exact return_value a seed A slack m n N k r key i t

theorem recover_sound (i : Sample slack m) (t : T) (e : ReturnProof a seed)
    (got : (recover a seed A slack m n N k r i t).1 = some e) :
    ∃ row, result A (initial a seed slack m i) = some row ∧ Proves (statement a seed row.1) e := by
  rw [recover_value] at got
  obtain ⟨key,hit,out⟩ := Option.bind_eq_some_iff.mp got
  exact resume_sound a seed A slack m n N k key i hit t e out

noncomputable def recoverMiss :=
  𝔼 i, 𝔼 t : T, indicator ((result A (initial a seed slack m i)).isSome = true ∧
    (recover a seed A slack m n N k r i t).1 = none)

theorem recover_miss :
    recoverMiss a seed A slack m n N k r = failure a seed A slack m n N k := by
  apply expect_congr rfl
  intro i _
  simp_rw [recover_value]
  unfold atReturn dropped
  cases got : R i with
  | none => simp [route,got]
  | some x =>
    have accepted : result A (initial a seed slack m i) = some x.val.first :=
      (retained_origin a seed A slack m i x got).2.1
    have zero : indicator False = 0 := by simp [indicator]
    simp [accepted,route,got,privateMiss,zero]

noncomputable def spent :=
  𝔼 i, 𝔼 t : T, ((recover a seed A slack m n N k r i t).2:ℝ)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
