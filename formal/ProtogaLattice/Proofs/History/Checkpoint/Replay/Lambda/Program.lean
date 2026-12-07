import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Evidence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.StageCharge

/-! # Correct terminal readings on a returned sixteen-leaf stacking extraction -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaProgram
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen
  CheckpointBlockExposure CheckpointBlockWork CheckpointBlockMatch CheckpointNestedBlock CheckpointEightProgram
  CheckpointStageCharge CheckpointLambdaEvidence OracleComp OracleSpec RoK.SelectedCheckpoint RoK.PermQuery Finset Fintype
open CheckpointLambdaBlock (rawInput)
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

abbrev Sixteen := Eight a seed × World × Eight a seed

noncomputable def gain (child : World → Option (Eight a seed)) (j slack : ℕ) : Meter a seed :=
  fun _ _ _ fresh _ p => 𝔼 bits, win (CheckpointLambdaTrial.run a seed fresh child p j slack bits)

open scoped Classical in
noncomputable def run (A : Producer a seed) (slack n m k j : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) j) (p : World) : Option (Sixteen a seed) :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => none
  | some original => if escape a seed A p then none else
      let x := rawInput a seed original.1 p
      match (inspect x B []).run (answer p) with
      | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 then
          CheckpointLambdaTrial.run a seed live.2.1 (CheckpointEightProgram.run a seed A slack n m k inner middle sigma)
            ⟨p,live.1⟩ j slack lambda
          else none
      | _ => none

theorem win_eq (A : Producer a seed) (slack n m k j : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k) (p : World) :
    (𝔼 bits, win (run a seed A slack n m k j inner middle sigma bits p)) =
      measured a seed (rawInput a seed) A
        (gain a seed (CheckpointEightProgram.run a seed A slack n m k inner middle sigma) j slack) p := by
  classical
  unfold run measured
  dsimp only
  cases raw : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [win]
  | some row =>
    dsimp only
    by_cases esc : escape a seed A p
    · simp [esc,win]
    simp only [ite_eq_right esc]
    cases site : (inspect (rawInput a seed row.1 p) (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      dsimp only
      by_cases live : RoK.Agrees p s.before ∧ rawInput a seed row.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5
      · simp only [dite_eq_left live,gain]
      · simp only [dite_eq_right live]; simp [win]
    | previous | inverse | absent => simp [win]

theorem original_evidence (A : Producer a seed) (slack n m k j : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) j) (p : World) (out : Sixteen a seed)
    (hit : run a seed A slack n m k j inner middle sigma lambda p = some out) :
    CheckpointEightProgram.run a seed A slack n m k inner middle sigma p = some out.1 ∧
      ReadingsOrBreak a seed p out.2.1 out.1 out.2.2 := by
  classical
  obtain ⟨l,q,r⟩ := out
  unfold run at hit
  dsimp only at hit
  cases raw : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [raw] at hit
  | some row =>
    simp only [raw] at hit
    by_cases esc : escape a seed A p
    · simp [esc] at hit
    simp only [ite_eq_right esc] at hit
    let x := rawInput a seed row.1 p
    cases site : (inspect x (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      simp only [← show x = rawInput a seed row.1 p from rfl,site] at hit
      split at hit
      next live =>
        obtain ⟨first,second,left,right,agree,good⟩ := CheckpointLambdaTrial.run_result a seed live.2.1 _
          ⟨p,live.1⟩ j slack lambda l r q hit
        refine ⟨first,?_⟩
        refine filtered_rows a seed A slack n m k inner middle sigma p q l r first second s ?_ agree (left.trans right.symm) ?_
        · change rawInput a seed l.1.1.1.1 p = x at left
          rw [left]
          exact site
        · change rawInput a seed l.1.1.1.1 p = x at left
          rw [left]
          exact good
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = rawInput a seed row.1 p from rfl,site] at hit; contradiction

theorem original_readings (A : Producer a seed) (slack n m k j : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) j) (p : World) (out : Sixteen a seed)
    (hit : run a seed A slack n m k j inner middle sigma lambda p = some out) :
    ReadingsOrBreak a seed p out.2.1 out.1 out.2.2 :=
  (original_evidence a seed A slack n m k j inner middle sigma lambda p out hit).2

end ProtogaLattice.Exec.IVC.CheckpointLambdaProgram
