import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Trial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Deployed.Round
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Uniform

/-! # Original-file-selected scalar retry at each sumcheck round -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockMatch CheckpointStageCharge CheckpointFullOutput
  CheckpointRealRound CheckpointFullRetry CheckpointRoundUniform CheckpointLambdaProgram
  RoK.PermQuery RoK.SelectedCheckpoint OracleComp OracleSpec Finset Fintype
open CheckpointRoundBlock (rawInput)
open CheckpointNestedBlock (win)
open scoped BigOperators
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8) (j : Fin 25)

noncomputable def address (out : Sixteen a seed) := rawInput a seed j out.1.1.1.1.1

open scoped Classical in
noncomputable def bad (q : World) (alt : Sixteen a seed) (old : Block) :=
  let d := alternate a seed j q alt
  decide (d ≠ 0 ∧ d.natDegree ≤ 8 ∧ d.eval (scalar old) = 0)

theorem neg_bad (q : World) (alt : Sixteen a seed) (old : Block) :
    bad a seed j q alt old = false ↔
      let d := alternate a seed j q alt
      d = 0 ∨ d.eval (scalar old) ≠ 0 := by
  classical
  let d := alternate a seed j q alt
  have degree : d.natDegree ≤ 8 := alternate_degree a seed j q alt
  change decide (d ≠ 0 ∧ d.natDegree ≤ 8 ∧ d.eval (scalar old) = 0) = false ↔ _
  rw [decide_eq_false_iff_not]
  by_cases zero : d = 0
  · exact ⟨fun _ => Or.inl zero,fun _ h => h.1 zero⟩
  · exact ⟨fun no => Or.inr (fun root => no ⟨zero,degree,root⟩),fun alt h => alt.elim zero (fun ne => ne h.2.2)⟩

variable {x : Block} {h : Hist Block} (fresh : x ∉ h.map Prod.fst) (child : World → Option (Sixteen a seed))

noncomputable abbrev readAt := CheckpointFullTrial.readAt (address a seed j)
noncomputable abbrev trial := CheckpointFullTrial.run (address a seed j) (bad a seed j) fresh child
noncomputable abbrev calls := CheckpointFullTrial.calls (address a seed j) fresh child

theorem bad_mass (q : World) (alt : Sixteen a seed) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 old : Unused h, flag (bad a seed j q alt old.val)) ≤ rootLoss N := by
  classical
  let d := alternate a seed j q alt
  change (𝔼 old : Unused h, flag (decide (d ≠ 0 ∧ d.natDegree ≤ 8 ∧ d.eval (scalar old.val) = 0))) ≤ _
  by_cases zero : d = 0
  · simp only [zero,ne_self_iff_false,false_and,decide_false,flag,Bool.false_eq_true,ite_false,expect_const_zero]
    unfold rootLoss
    positivity
  · have low : d.natDegree ≤ 8 := alternate_degree a seed j q alt
    simpa only [ne_eq,zero,not_false_eq_true,low,true_and,flag,decide_eq_true_eq] using unused_root d zero low h N size room

theorem fixed_rate (p₀ : Completion h) (N n slack : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 p : Completion h, win (readAt a seed j x child p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (trial a seed j fresh child p n slack bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^slack) + rootLoss N :=
  CheckpointFullTrial.fixed_rate (address a seed j) (bad a seed j) fresh child p₀ n slack (rootLoss N)
    (by unfold rootLoss; positivity) (fun q alt _ => bad_mass a seed j q.val alt N size room)

theorem fixed_work (p₀ : Completion h) (n slack : ℕ) :
    (𝔼 p : Completion h, 𝔼 bits, ((calls a seed j fresh child p n slack bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n slack :=
  CheckpointFullTrial.fixed_work (address a seed j) fresh child p₀ n slack

variable (A : Producer a seed)
noncomputable def gain (child : World → Option (Sixteen a seed)) (n slack : ℕ) : Meter a seed :=
  fun _ _ _ fresh _ p => 𝔼 bits, win (trial a seed j fresh child p n slack bits)

open scoped Classical in
noncomputable def counted (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) : Option (Sixteen a seed × World × Sixteen a seed) × ℕ :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => (none,0)
  | some original => if escape a seed A p then (none,0) else
    let x := rawInput a seed j original.1 p
    match (inspect x B []).run (answer p) with
    | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 then
        CheckpointFullTrial.counted (address a seed j) (bad a seed j) live.2.1 child ⟨p,live.1⟩ n slack bits else (none,0)
    | _ => (none,0)

noncomputable def run (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) :=
  (counted a seed A j child n slack bits p).1

theorem counted_result (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) :
    (counted a seed A j child n slack bits p).1 = run a seed A j child n slack bits p := rfl

theorem counted_le (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) :
    (counted a seed A j child n slack bits p).2 ≤ n := by
  unfold counted
  dsimp only
  split
  · exact Nat.zero_le _
  · split
    · exact Nat.zero_le _
    · split
      · split
        · exact CheckpointFullTrial.count_le (address a seed j) _ child _ n slack bits
        · exact Nat.zero_le _
      · exact Nat.zero_le _

noncomputable def work (child : World → Option (Sixteen a seed)) (n slack : ℕ) : Meter a seed :=
  fun _ _ _ fresh _ p => 𝔼 bits, ((calls a seed j fresh child p n slack bits) : ℝ)

theorem measured_eq (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ) (p : World)
    (score : Option (Sixteen a seed × World × Sixteen a seed) × ℕ → ℝ) (zero : score (none,0) = 0) :
    (𝔼 bits, score (counted a seed A j child n slack bits p)) =
      measured a seed (rawInput a seed j) A (fun _ _ _ fresh _ q => 𝔼 bits, score
        (CheckpointFullTrial.counted (address a seed j) (bad a seed j) fresh child q n slack bits)) p := by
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
    cases site : (inspect (rawInput a seed j row.1 p) (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      dsimp only
      by_cases live : RoK.Agrees p s.before ∧ rawInput a seed j row.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Q^5
      · simp only [dite_eq_left live]
      · simp only [dite_eq_right live]; simp [zero]
    | previous | inverse | absent => simp [zero]

theorem win_eq (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ) (p : World) :
    (𝔼 bits, win (run a seed A j child n slack bits p)) = measured a seed (rawInput a seed j) A (gain a seed j child n slack) p :=
  measured_eq a seed A j child n slack p (fun pair => win pair.1) rfl

theorem calls_eq (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ) (p : World) :
    (𝔼 bits, ((counted a seed A j child n slack bits p).2 : ℝ)) =
      measured a seed (rawInput a seed j) A (work a seed j child n slack) p :=
  measured_eq a seed A j child n slack p (fun pair => (pair.2 : ℝ)) (by simp)

theorem run_result (A : Producer a seed) (j : Fin 25) (child : World → Option (Sixteen a seed)) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) (l : Sixteen a seed) (q : World) (r : Sixteen a seed)
    (hit : run a seed A j child n slack bits p = some (l,q,r)) :
    child p = some l ∧ child q = some r ∧ ∃ s : Site Block (Option (Submission a seed)),
      (inspect (rawInput a seed j l.1.1.1.1.1 p) (forward (guardedRun a seed A)) []).run (answer p) = .found s ∧
      RoK.Agrees q s.before ∧ rawInput a seed j l.1.1.1.1.1 p = rawInput a seed j r.1.1.1.1.1 q ∧
      (let d := alternate a seed j q r
       d = 0 ∨ d.eval (scalar (p (rawInput a seed j l.1.1.1.1.1 p))) ≠ 0) := by
  classical
  unfold run counted at hit
  dsimp only at hit
  cases raw : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [raw] at hit
  | some row =>
    simp only [raw] at hit
    by_cases esc : escape a seed A p
    · simp [esc] at hit
    simp only [ite_eq_right esc] at hit
    let x := rawInput a seed j row.1 p
    cases site : (inspect x (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      simp only [← show x = rawInput a seed j row.1 p from rfl,site] at hit
      split at hit
      next live =>
        obtain ⟨first,second,left,right,agree,good⟩ := CheckpointFullTrial.run_result (address a seed j) (bad a seed j)
          live.2.1 child ⟨p,live.1⟩ n slack bits l r q hit
        change rawInput a seed j l.1.1.1.1.1 p = x at left
        refine ⟨first,second,s,?_,agree,left.trans right.symm,?_⟩
        · rw [left]; exact site
        · rw [left]; exact (neg_bad a seed j q r (p x)).mp good
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = rawInput a seed j row.1 p from rfl,site] at hit; contradiction

end ProtogaLattice.Exec.IVC.CheckpointRoundTrial
