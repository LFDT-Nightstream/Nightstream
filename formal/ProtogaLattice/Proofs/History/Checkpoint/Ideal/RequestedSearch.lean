import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedLog

/-! # Fresh independent requests until the first matching return or packet failure -/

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
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => bitPrice slack k
local notation "rule" => select a seed A slack m
local notation "trial" => measuredDraw a seed A slack m N k rate
local notation "u" => 320+slack
local notation "v" => 1024*k
variable (key : VisitKey) (i : Sample slack m)
local notation "step" => privateStream a seed A slack m N k key i
local notation "finishLog" => joinLog a seed A slack m i
local notation "search" => untilMatch (trial key) (rule key i)

noncomputable def streamSearch (base : Cache Block) :
    ℕ → BitSource slack k (Option (ReturnProof a seed))
  | 0 => .finish none
  | j+1 => (step base).bind fun
    | none => streamSearch base j
    | some e => .finish e

attribute [local irreducible] measuredDraw select joinLog privateStream route

theorem search_law (hit : S i = some key) (g : Option (ReturnProof a seed) → ℕ → ℝ) :
    (streamSearch a seed A slack m N k key i (loadKey key) n).law u v g =
      𝔼 t : T, g ((search n t).1.bind finishLog) (search n t).2 := by
  induction n generalizing g with
  | zero => simp [streamSearch,Source.law,untilMatch]
  | succ j ih =>
    rw [streamSearch,Source.law_bind,private_law a seed A slack m N k key i hit,Retry.mean_step]
    apply expect_congr rfl
    intro c _
    simp only [decideReturn,untilMatch]
    cases done (rule key i) (trial key c).1 with
    | true => simp [Source.law]
    | false =>
      simp only [Bool.false_eq_true,ite_false]
      exact ih _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
