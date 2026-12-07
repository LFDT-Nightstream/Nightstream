import ProtogaLattice.Proofs.History.Recovery.Base.Program
import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedMass

/-! # Choosing the replay depth from the submitted clear claim -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseDriver
open AdaptiveFoldGame CheckpointReachedPair CheckpointHistoryReplay CheckpointBlockWork CheckpointPermutation
  CheckpointVerifierBudget CheckpointBlockChosen LaneCost Protocols.IVC OracleComp OracleSpec Finset
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
local notation "pinned" => CheckpointDeployedWorld.world
local notation "seed" => List.ofFn setup.seed

def depth (steps : ℕ) : Fin 64 := ⟨min 63 (steps-1),by omega⟩

abbrev Coins := Tapes schedule 63

def trim {d n : ℕ} (h : d ≤ n) : Tapes schedule n → Tapes schedule d :=
  Nat.leRecOn (motive := fun k => Tapes schedule k → Tapes schedule d) h
    (fun previous bits => previous bits.2) id

theorem trim_uniform {d n : ℕ} (h : d ≤ n) (score : Tapes schedule d → ℝ) :
    (𝔼 bits : Tapes schedule n, score (trim schedule h bits)) = 𝔼 bits, score bits := by
  induction n, h using Nat.le_induction with
  | base => simp only [trim,Nat.leRecOn_self,id_eq]
  | succ n h ih =>
    rw [CheckpointHistoryLoss.tape_split schedule]
    simpa only [trim,Nat.leRecOn_succ h,Fintype.expect_const] using ih

def tape (bits : Coins schedule) (n : ℕ) (h : n ≤ 63) := trim schedule h bits

variable (A : CheckpointClearHistory.Producer setup) (bits : Coins schedule)

noncomputable def run := A >>= fun claim =>
  let d := depth claim.steps
  CheckpointBaseProgram.run setup (CheckpointCappedHistory.finish setup schedule cap d
    (CheckpointClearHistory.start setup A) (tape schedule bits d (by omega)))

theorem calls (S : ℕ) (bound : MixedBound A S) :
    MixedBound (run setup schedule cap A bits) (S + ((S + ∑ j ∈ range 63, cap j) + rowCost setup.app seed)) := by
  apply appendBudget bound
  intro claim
  let d := depth claim.steps
  have range : d.val ≤ 63 := by omega
  have small := sum_le_sum_of_subset_of_nonneg (range_mono range) (fun x _ _ => Nat.zero_le (cap x))
  exact monoBudget _ (CheckpointBaseProgram.calls setup schedule cap d _
    S (tape schedule bits d range) (CheckpointClearHistory.start_budget setup A S bound))
    (Nat.add_le_add_right (Nat.add_le_add_left small S) _)

theorem value :
    let original := CheckpointClearHistory.original setup A pinned
    let d := depth original.steps
    let last := CheckpointCappedHistory.finish setup schedule cap d (CheckpointClearHistory.start setup A)
      (tape schedule bits d (by omega))
    evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup schedule cap A bits)) =
      CheckpointBaseCompletion.complete setup (stateAt setup last pinned).2.2 := by
  intro original d last
  rw [(mixed setup.app seed pinned _).1,run,evalWithAnswerFn_bind]
  change evalWithAnswerFn _ (CheckpointBaseProgram.run setup last) = _
  exact ((mixed setup.app seed pinned _).1.symm.trans (CheckpointBaseProgram.run_value setup last))

theorem outcome :
    let claim := CheckpointClearHistory.original setup A pinned
    let d := depth claim.steps
    let start := CheckpointClearHistory.start setup A
    let coins := tape schedule bits d (by omega)
    let final := stateAt setup (CheckpointCappedHistory.finish setup schedule cap d start coins) pinned
    let result := evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup schedule cap A bits))
    clearAccepts setup.app seed claim →
      (∃ e, result = some e ∧ e.Valid setup.lane.scheme (setup.app.relation seed) claim ∧ counterSafe (.done e)) ∨
      CheckpointCappedHistory.occurs setup schedule cap (CheckpointCappedHistory.missed setup) d start coins pinned ∨
      (∃ z0 zi ws f, final.2.2 = .fold 1 z0 zi ws f ∧ f.folds = 0 ∧
        setup.lane.dk.cs.satC (pubZC setup.lane.lay setup.lane.dk.cs f.fresh.2
          (CheckpointBaseOpening.recover setup.app seed f)) = false) := by
  intro claim d start coins final result ok
  have limit := ClearVerifierDepth.accepted_steps setup.app seed claim ok
  have within : claim.steps ≤ d.val+1 := by dsimp [d,depth]; omega
  rw [show result = CheckpointBaseCompletion.complete setup final.2.2 from value setup schedule cap A bits]
  exact CheckpointBaseCompletion.classify setup schedule cap d A coins within ok

def Valid : Prop :=
  let claim := CheckpointClearHistory.original setup A pinned
  let result := evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup schedule cap A bits))
  ∃ e, result = some e ∧ e.Valid setup.lane.scheme (setup.app.relation seed) claim ∧ counterSafe (.done e)

def BaseFailure : Prop :=
  let d := depth (CheckpointClearHistory.original setup A pinned).steps
  let stage := CheckpointCappedHistory.finish setup schedule cap d (CheckpointClearHistory.start setup A)
    (tape schedule bits d (by omega))
  ∃ z0 zi ws f, (stateAt setup stage pinned).2.2 = .fold 1 z0 zi ws f ∧ f.folds = 0 ∧
    setup.lane.dk.cs.satC (pubZC setup.lane.lay setup.lane.dk.cs f.fresh.2
      (CheckpointBaseOpening.recover setup.app seed f)) = false

open scoped Classical in
theorem loss (accepted : clearAccepts setup.app seed (CheckpointClearHistory.original setup A pinned)) :
    let d := depth (CheckpointClearHistory.original setup A pinned).steps
    let start := CheckpointClearHistory.start setup A
    (𝔼 bits : Coins schedule, if Valid setup schedule cap A bits then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cap d start +
        𝔼 bits : Coins schedule, if BaseFailure setup schedule cap A bits then (1:ℝ) else 0 := by
  classical
  intro d start
  let miss := fun t => CheckpointCappedHistory.occurs setup schedule cap (CheckpointCappedHistory.missed setup)
    d start t pinned
  let score := fun t => if miss t then (1:ℝ) else 0
  have exactMass := (trim_uniform schedule (show d.val ≤ 63 by omega) score).trans
    (CheckpointDeployedMass.reached_exact setup schedule cap d start)
  rw [←exactMass,←expect_add_distrib]
  apply expect_le_expect
  intro b _
  have cases := outcome setup schedule cap A b accepted
  change Valid setup schedule cap A b ∨ miss (trim schedule _ b) ∨ BaseFailure setup schedule cap A b at cases
  dsimp only [score]
  split_ifs <;> norm_num
  tauto

end ProtogaLattice.Exec.IVC.CheckpointBaseDriver
