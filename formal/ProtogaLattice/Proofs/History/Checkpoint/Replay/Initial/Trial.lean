import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.WalkTrial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Deployed.Initial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.StageCharge

/-! # Rewinding all three initial field challenges at the original statement -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockMatch CheckpointStageCharge CheckpointEightProgram
  CheckpointRoundCausal CheckpointBlockLeaf CheckpointFullRetry CheckpointSampledWork
  RoK.PermQuery RoK.SelectedCheckpoint OracleComp OracleSpec Finset Fintype
open CheckpointInitialBlock (rawInput)
open CheckpointNestedBlock (win)
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)
abbrev Child := World → Option (Eight a seed)

noncomputable def address (out : Eight a seed) := rawInput a seed out.1.1.1.1

open scoped Classical in
noncomputable def bad (alt : World × Eight a seed) (r : CheckpointInitialWalk.Rates) :=
  let v := CheckpointInitialUniform.pack r
  decide (¬CheckpointRealInitial.jointSafe a seed alt.2.1.1.1.1 (CheckpointLambdaPair.opening a seed alt.1 alt.2)
    v.1 v.2.1 v.2.2.1)

theorem rare (q : World) (out : Eight a seed) :
    (𝔼 r, flag (bad a seed (q,out) r)) ≤ 27/(Q:ℝ)^2 := by
  classical
  let f := out.1.1.1.1
  let uv := CheckpointLambdaPair.opening a seed q out
  by_cases valid : CheckpointPairValidity.Valid a seed f uv
  · simp only [bad,CheckpointRealInitial.jointSafe,show CheckpointPairValidity.Valid a seed out.1.1.1.1
        (CheckpointLambdaPair.opening a seed q out) from valid,true_or,not_true_eq_false,decide_false,flag,
        Bool.false_eq_true,ite_false,expect_const_zero]
    positivity
  · have zero := CheckpointInitialUniform.invalid_root a seed f uv valid
    change (𝔼 r, flag (decide (¬CheckpointRealInitial.jointSafe a seed f uv (CheckpointInitialUniform.pack r).1
      (CheckpointInitialUniform.pack r).2.1 (CheckpointInitialUniform.pack r).2.2.1))) ≤ _
    simpa only [CheckpointRealInitial.jointSafe,CheckpointRealInitial.residual,valid,false_or,ne_eq,not_not,flag,
      decide_eq_true_eq] using zero

noncomputable abbrev readAt := CheckpointFullTrial.readAt (address a seed)
noncomputable abbrev selected (x : Block) (child : Child a seed) {h : CheckpointInitialWalk.History}
    (p : CheckpointFullOutput.Completion h) (n slack : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) n) :=
  CheckpointWalkTrial.run (readAt a seed x child) (bad a seed) p x n slack bits

open scoped Classical in
noncomputable def counted (A : Producer a seed) (child : World → Option (Eight a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) n) (p : World) : Option (Eight a seed × World × Eight a seed) × ℕ :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => (none,0)
  | some original => if escape a seed A p then (none,0) else
    let x := rawInput a seed original.1 p
    match (inspect x B []).run (answer p) with
    | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 then
        selected a seed x child ⟨p,live.1⟩ n slack bits else (none,0)
    | _ => (none,0)

noncomputable def run (A : Producer a seed) (child : World → Option (Eight a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) n) (p : World) :=
  (counted a seed A child n slack bits p).1

theorem measured_eq (A : Producer a seed) (child : World → Option (Eight a seed)) (n slack : ℕ) (p : World)
    (score : Option (Eight a seed × World × Eight a seed) × ℕ → ℝ) (zero : score (none,0) = 0) :
    (𝔼 bits, score (counted a seed A child n slack bits p)) =
      measured a seed (rawInput a seed) A (fun x _ _ _ _ q => 𝔼 bits, score
        (selected a seed x child q n slack bits)) p := by
  classical
  unfold counted measured
  dsimp only
  cases raw : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [zero]
  | some row =>
    dsimp only
    by_cases esc : escape a seed A p
    · simp [esc,zero]
    simp only [ite_eq_right esc]
    cases site : (inspect (rawInput a seed row.1 p) (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      dsimp only
      by_cases live : RoK.Agrees p s.before ∧ rawInput a seed row.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Q^5
      · simp only [dite_eq_left live]
      · simp only [dite_eq_right live]; simp [zero]
    | previous | inverse | absent => simp [zero]

theorem run_result (A : Producer a seed) (child : World → Option (Eight a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) n) (p : World) (l : Eight a seed) (q : World) (r : Eight a seed)
    (hit : (counted a seed A child n slack bits p).1 = some (l,q,r)) :
    child p = some l ∧ child q = some r ∧ ∃ s : Site Block (Option (Submission a seed)),
      (inspect (rawInput a seed l.1.1.1.1 p) (forward (guardedRun a seed A)) []).run (answer p) = .found s ∧
      RoK.Agrees q s.before ∧ rawInput a seed l.1.1.1.1 p = rawInput a seed r.1.1.1.1 q ∧
      (let c := ch a seed (leafOracle a seed p) l.1.1.1.1
       CheckpointRealInitial.jointSafe a seed r.1.1.1.1 (CheckpointLambdaPair.opening a seed q r) c.α c.βlo c.γ) := by
  classical
  unfold counted at hit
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
        obtain ⟨first,second,agree,good⟩ := CheckpointWalkTrial.run_result (readAt a seed x child) (bad a seed)
          ⟨p,live.1⟩ x n slack bits l q r hit
        obtain ⟨first,left⟩ := (CheckpointFullTrial.accepted (address a seed) x child p l).mp first
        obtain ⟨second,right⟩ := (CheckpointFullTrial.accepted (address a seed) x child q r).mp second
        change rawInput a seed l.1.1.1.1 p = x at left
        refine ⟨first,second,s,?_,agree,left.trans right.symm,?_⟩
        · rw [left]; exact site
        · obtain ⟨alpha,beta,gamma⟩ := CheckpointInitialBlock.file_challenges a seed l.1.1.1.1 p
          dsimp only
          rw [alpha,beta,gamma,left]
          simpa only [bad,decide_eq_false_iff_not,not_not] using good
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = rawInput a seed row.1 p from rfl,site] at hit; contradiction

end ProtogaLattice.Exec.IVC.CheckpointInitialTrial
