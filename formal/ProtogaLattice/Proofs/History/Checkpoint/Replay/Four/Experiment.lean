import ProtogaLattice.Proofs.History.Checkpoint.Replay.Four.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Four.Opening

/-! # A callable four-leaf extractor for the original checked run and its returned file -/

namespace ProtogaLattice.Exec.IVC.CheckpointFourExperiment
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock
  CheckpointSelectedCharge CheckpointNestedBlock CheckpointAlphaBlock CheckpointBlockAlpha
  CheckpointFourRate CheckpointBlockYield RoK.PermQuery RoK.SelectedCheckpoint Finset Fintype
open OracleComp OracleSpec
open scoped BigOperators
variable (a : Application) (seed : List UInt8)
abbrev Pair := Row a seed × World × Row a seed
abbrev Four := Pair a seed × World × Pair a seed

open scoped Classical in
noncomputable def run (A : Producer a seed) (slack n m : ℕ)
    (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) (p : World) : Option (Four a seed) :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => none
  | some original => if escape a seed A p then none else
      let x := finalInput a seed original.1 p
      match (inspect x B []).run (answer p) with
      | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 then
          tree live.2.1 live.2.2 (report a seed x s.next s.before) slack n m i o p
          else none
      | _ => none

theorem win_eq (A : Producer a seed) (slack n m : ℕ) (p : World) :
    (𝔼 i, 𝔼 o, win (run a seed A slack n m i o p)) = measured a seed A (yieldAt a seed n m slack) p := by
  classical
  unfold run measured CheckpointStageCharge.measured
  dsimp only
  cases one : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [win]
  | some r =>
    dsimp only
    by_cases esc : escape a seed A p
    · simp [esc,win]
    · simp only [ite_eq_right esc]
      cases site : (inspect (finalInput a seed r.1 p) (forward (checkedProgram a seed A)) []).run (answer p) with
      | found s =>
        dsimp only
        by_cases live : RoK.Agrees p s.before ∧ finalInput a seed r.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5
        · simp only [dite_eq_left live,yieldAt]
        · simp only [dite_eq_right live]; simp [win]
      | previous | inverse | absent => simp [win]

theorem original_evidence (A : Producer a seed) (slack n m : ℕ)
    (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) (p : World)
    (r t g z : Row a seed) (u w v : World)
    (hit : run a seed A slack n m i o p = some ((r,u,t),w,(g,v,z))) :
    let P : Fin 4 → World := ![p,u,w.trans exchange.symm,v]
    let rows : Fin 4 → Row a seed := ![r,t,g,z]
    CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p ∧
      RowsOrBreak a seed P rows ∧
      (∀ i, evalWithAnswerFn (answers (P i)) (simulateQ (lower a seed) (verified a seed A)) = some (rows i)) ∧
      (∀ i, CheckpointRingFork.addr a seed .sigma (rows i).1 = CheckpointRingFork.addr a seed .sigma r.1) ∧
      (CheckpointLeaf.read a seed (CheckpointBlockLeaf.leafOracle a seed p) r).1 ≠
        (CheckpointLeaf.read a seed (CheckpointBlockLeaf.leafOracle a seed u) t).1 := by
  intro _ _
  classical
  unfold run at hit
  dsimp only at hit
  cases orig : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [orig] at hit
  | some row =>
    simp only [orig] at hit
    by_cases esc : escape a seed A p
    · simp [esc] at hit
    simp only [ite_eq_right esc] at hit
    let x := finalInput a seed row.1 p
    cases site : (inspect x (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      simp only [← show x = finalInput a seed row.1 p from rfl,site] at hit
      split at hit
      next live =>
        have actual := (guard_value a seed p (verified a seed A)).symm.trans ((forward_run p _).symm.trans orig)
        obtain ⟨_,evidence⟩ := CheckpointFourOpening.tree_evidence a seed A row s ⟨p,live.1⟩ actual esc site live.2.1 live.2.2
          slack n m i o r u t w g v z hit
        exact ⟨esc,evidence⟩
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = finalInput a seed row.1 p from rfl,site] at hit; contradiction

theorem original_rows (A : Producer a seed) (slack n m : ℕ)
    (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) (p : World)
    (r t g z : Row a seed) (u w v : World)
    (hit : run a seed A slack n m i o p = some ((r,u,t),w,(g,v,z))) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r ∧
    RowsOrBreak a seed ![p,u,w.trans exchange.symm,v] ![r,t,g,z] := by
  have facts := original_evidence a seed A slack n m i o p r t g z u w v hit
  exact ⟨facts.2.2.1 0,facts.2.1⟩

theorem original_yield (A : Producer a seed) (N n m slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N*retryLoss N n m slack) ≤
      (𝔼 p : World, 𝔼 i, 𝔼 o, win (run a seed A slack n m i o p)) ∧
    (𝔼 p : World, measured a seed A (callsAt a seed n m slack) p) ≤ N*reportCalls n m slack := by
  simp_rw [win_eq]
  exact yield_and_work a seed A N n m slack budget room

end ProtogaLattice.Exec.IVC.CheckpointFourExperiment
