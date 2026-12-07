import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Experiment
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Trial

/-! # Eight checked reports from the three finite retry tapes of the original run -/

namespace ProtogaLattice.Exec.IVC.CheckpointEightProgram
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointFinalBlock
  CheckpointBlockChosen CheckpointBlockVisit CheckpointBlockExposure CheckpointBlockLeaf CheckpointBlockMatch
  CheckpointAlphaBlock CheckpointNestedBlock CheckpointPredecessor CheckpointJointSum
  CheckpointEightRows CheckpointSupport CheckpointSigmaTrial CheckpointBlockWork
  RoK.PermQuery RoK.SelectedCheckpoint OracleComp OracleSpec Finset Fintype
open CheckpointSigmaBlock (rawInput)
open CheckpointFourExperiment (Four)
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

abbrev Eight := Four a seed × World × Four a seed

open scoped Classical in
noncomputable def run (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (tape : Retry.Tape (Coin slack) k) (p : World) : Option (Eight a seed) :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => none
  | some original => if escape a seed A p then none else
      let x := rawInput a seed original.1 p
      match (inspect x B []).run (answer p) with
      | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 then
          outer a seed live.2.1 live.2.2 (CheckpointFourExperiment.run a seed A slack n m inner middle) slack k tape p
          else none
      | _ => none

theorem win_eq (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m) (p : World) :
    (𝔼 tape, win (run a seed A slack n m k inner middle tape p)) =
      CheckpointStageCharge.measured a seed (rawInput a seed) A
        (gain a seed (CheckpointFourExperiment.run a seed A slack n m inner middle) slack k) p := by
  classical
  unfold run CheckpointStageCharge.measured
  dsimp only
  cases one : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [win]
  | some r =>
    dsimp only
    by_cases esc : escape a seed A p
    · simp [esc,win]
    simp only [ite_eq_right esc]
    cases site : (inspect (rawInput a seed r.1 p) (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      dsimp only
      by_cases live : RoK.Agrees p s.before ∧ rawInput a seed r.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5
      · simp only [dite_eq_left live,gain]
      · simp only [dite_eq_right live]; simp [win]
    | previous | inverse | absent => simp [win]

theorem filtered (x : Block) (child : World → Option (Four a seed)) (p : World) (t : Four a seed)
    (hit : atInput a seed x child p = some t) : child p = some t ∧ rawInput a seed t.1.1.1 p = x := by
  classical
  unfold atInput at hit
  cases out : child p with
  | none => simp [out] at hit
  | some z =>
    simp only [out,Option.bind_some,bind] at hit
    split at hit
    next same =>
      cases Option.some.inj hit
      exact ⟨rfl,same⟩
    next => contradiction

theorem outer_result {x : Block} {h : List (Block × Block)} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (child : World → Option (Four a seed)) (slack k : ℕ) (tape : Retry.Tape (Coin slack) k)
    (l : Four a seed) (w : World) (r : Four a seed)
    (got : outer a seed fresh room child slack k tape p.val = some (l,w,r)) :
    let q := w.trans exchange.symm
    (child p.val = some l ∧ rawInput a seed l.1.1.1 p.val = x) ∧
      (child q = some r ∧ rawInput a seed r.1.1.1 q = x) ∧ RoK.Agrees q h ∧
      CheckpointFinalEntry.decode (alphaWords (q x)) ≠ CheckpointFinalEntry.decode (alphaWords (p.val x)) := by
  intro q
  let test := atInput a seed x child
  let flipped := fun w : World => test (w.trans exchange.symm)
  obtain ⟨left,right⟩ := branch_parts (worldEquiv h p) (fresh_swap h fresh) (swapRoom room) flipped slack k tape l w r got
  change test ((p.val.trans exchange).trans exchange.symm) = some l at left
  simp only [Equiv.trans_assoc,Equiv.self_trans_symm,Equiv.trans_refl] at left
  obtain ⟨alt,agree,_,diff⟩ := slot_result p fresh room test k _ w r right
  exact ⟨filtered a seed _ _ _ _ left,filtered a seed _ _ _ _ alt,agree,diff⟩

def Evidence (p : World) (out : Eight a seed) : Prop :=
  let q := out.2.1.trans exchange.symm
  let roots := fun b : Bool => if b then q else p
  let t := fun b : Bool => if b then out.2.2 else out.1
  let worlds := fun b => ![roots b,(t b).1.2.1,(t b).2.1.trans exchange.symm,(t b).2.2.2.1]
  let rows := fun b => ![(t b).1.1,(t b).1.2.2,(t b).2.2.1,(t b).2.2.2.2]
  let oracle := fun b => leafOracle a seed (roots b)
  let base := fun b => (t b).1.1.1
  let opening := fun b => candidate (CheckpointLeaf.read a seed (oracle b) (t b).1.1)
    (CheckpointLeaf.read a seed (leafOracle a seed (t b).1.2.1) (t b).1.2.2)
  Break a seed worlds rows ∨
    (∀ bit : Bool, witnessRow a seed (oracle false) (base false) (if bit then (opening false).2 else (opening false).1) bit = 0 ∧
      witnessRow a seed (oracle true) (base true) (if bit then (opening true).2 else (opening true).1) bit = 0) ∧
    ((base false).proof.F 0).toRq = 0 ∧ ((base true).proof.F 0).toRq = 0

theorem original_rows (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (tape : Retry.Tape (Coin slack) k) (p : World) (out : Eight a seed)
    (hit : run a seed A slack n m k inner middle tape p = some out) : Evidence a seed p out := by
  classical
  obtain ⟨l,w,r⟩ := out
  unfold run at hit
  dsimp only at hit
  cases orig : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [orig] at hit
  | some row =>
    simp only [orig] at hit
    by_cases esc : escape a seed A p
    · simp [esc] at hit
    simp only [ite_eq_right esc] at hit
    let x := rawInput a seed row.1 p
    cases site : (inspect x (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      simp only [← show x = rawInput a seed row.1 p from rfl,site] at hit
      split at hit
      next live =>
        let q := w.trans exchange.symm
        obtain ⟨old,alt,agree,diff⟩ := outer_result a seed ⟨p,live.1⟩ live.2.1 live.2.2 _ slack k tape l w r hit
        let roots := fun b : Bool => if b then q else p
        let T := fun b : Bool => if b then r else l
        refine two_original_runs a seed A roots slack n m (fun _ => inner) (fun _ => middle)
          (fun b => (T b).1.1) (fun b => (T b).1.2.1) (fun b => (T b).1.2.2) (fun b => (T b).2.1)
          (fun b => (T b).2.2.1) (fun b => (T b).2.2.2.1) (fun b => (T b).2.2.2.2) ?_ s ?_ agree ?_ ?_
        · intro b; cases b
          · exact old.1
          · exact alt.1
        · change (inspect (rawInput a seed l.1.1.1 p) _ []).run _ = _
          rw [old.2]
          exact site
        · exact old.2.trans alt.2.symm
        · change CheckpointFinalEntry.decode (alphaWords (p (rawInput a seed l.1.1.1 p))) ≠
            CheckpointFinalEntry.decode (alphaWords (q (rawInput a seed l.1.1.1 p)))
          rw [old.2]
          exact diff.symm
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = rawInput a seed row.1 p from rfl,site] at hit; contradiction

end ProtogaLattice.Exec.IVC.CheckpointEightProgram
