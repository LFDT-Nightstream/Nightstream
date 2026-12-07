import ProtogaLattice.Proofs.History.Recovery.Base.Rescue

/-! # Last-fold retry on the reached prefix of the original clear claim -/

namespace ProtogaLattice.Exec.IVC.CheckpointRescuedHistory
open AdaptiveFoldGame CheckpointBlockWork CheckpointPermutation CheckpointHistoryReplay CheckpointReachedPair
  CheckpointVerifierBudget InitialHistoryRecord HistoryChainSoundness CheckpointBaseDriver
  LaneCost Protocols.IVC OracleComp OracleSpec Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ) (A : CheckpointClearHistory.Producer setup)
variable (c : Limits) (L : ℕ) (bits : Coins schedule)
local notation "seed" => List.ofFn setup.seed
local notation "pinned" => CheckpointDeployedWorld.world

noncomputable def reachedStage (steps : ℕ) :=
  let d := depth steps
  CheckpointCappedHistory.finish setup schedule cap d (CheckpointClearHistory.start setup A)
    (tape schedule bits d (Nat.le_of_lt_succ d.isLt))

noncomputable def run (b : c.Tape) := A >>= fun claim =>
  CheckpointBaseRescue.run setup (reachedStage setup schedule cap A bits claim.steps) c L b

local notation "orig" => CheckpointClearHistory.original setup A pinned
local notation "last" => reachedStage setup schedule cap A bits (Claim.steps orig)

theorem calls (b : c.Tape) (S : ℕ) (h : MixedBound A S) :
    MixedBound (run setup schedule cap A c L bits b)
      (S + ((S + ∑ j ∈ range 63, cap j) + (rowCost setup.app seed + L))) := by
  apply appendBudget h
  intro claim
  apply CheckpointBaseRescue.calls
  let d := depth claim.steps
  have bound := CheckpointCappedHistory.total_calls setup schedule cap d (CheckpointClearHistory.start setup A) S
    (tape schedule bits d (Nat.le_of_lt_succ d.isLt)) (CheckpointClearHistory.start_budget setup A S h)
  have small := sum_le_sum_of_subset_of_nonneg (range_mono (Nat.le_of_lt_succ d.isLt)) (fun j _ _ => Nat.zero_le (cap j))
  exact monoBudget _ bound (Nat.add_le_add_left small S)

theorem value (b : c.Tape) :
    evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup schedule cap A c L bits b)) =
      evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (CheckpointBaseRescue.run setup last c L b)) := by
  rw [(mixed setup.app seed pinned _).1,run,evalWithAnswerFn_bind,(mixed setup.app seed pinned _).1]
  rfl

def Missed : Prop :=
  let d := depth (orig).steps
  CheckpointCappedHistory.occurs setup schedule cap (CheckpointCappedHistory.missed setup) d
    (CheckpointClearHistory.start setup A) (tape schedule bits d (Nat.le_of_lt_succ d.isLt)) pinned

noncomputable def tailLoss : ℝ :=
  if Missed setup schedule cap A bits then 0 else
    if CheckpointBaseCompletion.complete setup (stateAt setup last pinned).2.2 = none then
      CheckpointDeployedMass.stageMass setup c last L else 0

def Valid (b : c.Tape) : Prop :=
  ∃ e, evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (run setup schedule cap A c L bits b)) = some e ∧
    e.Valid setup.lane.scheme (setup.app.relation seed) orig ∧ counterSafe (.done e)

theorem on_tape (ok : clearAccepts setup.app seed orig) :
    (𝔼 b : c.Tape, if Valid setup schedule cap A c L bits b then (0:ℝ) else 1) ≤
      (if Missed setup schedule cap A bits then 1 else 0) + tailLoss setup schedule cap A c L bits := by
  let d := depth (orig).steps
  let start := CheckpointClearHistory.start setup A
  let coins := tape schedule bits d (Nat.le_of_lt_succ d.isLt)
  have limit := ClearVerifierDepth.accepted_steps setup.app seed orig ok
  by_cases missed : Missed setup schedule cap A bits
  · simp only [tailLoss,ite_eq_left missed,add_zero]
    exact expect_le univ_nonempty fun _ _ => by split <;> norm_num
  simp only [tailLoss,ite_eq_right missed,zero_add]
  have within : (orig).steps ≤ d.val+1 := by dsimp only [d,depth]; omega
  have first := CheckpointClearHistory.start_value setup A pinned
  have init := HistoryChainSoundness.initial ⟨setup,orig⟩ within ok
  rw [← first] at init
  have inv := CheckpointBaseCompletion.preserved setup schedule cap d start coins init missed
  have root := congrArg Prod.fst (eq_of_heq (Sigma.mk.inj first).2)
  have same := (CheckpointCappedHistory.same_claim setup schedule cap d start coins pinned).trans root
  change (stateAt setup last pinned).2.1 = orig at same
  have range : (stateAt setup last pinned).2.1.steps < Params.v1Modulus := by rw [same]; exact lt_of_le_of_lt limit (by decide)
  apply le_trans _ (CheckpointBaseRescue.loss setup last c L inv range)
  apply expect_le_expect
  intro b _
  have eqn : Valid setup schedule cap A c L bits b ↔ CheckpointBaseRescue.Valid setup last c L b := by
    unfold Valid CheckpointBaseRescue.Valid
    rw [same,value]
  rw [eqn]

theorem loss (ok : clearAccepts setup.app seed orig) :
    (𝔼 bits : Coins schedule, 𝔼 b : c.Tape, if Valid setup schedule cap A c L bits b then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cap (depth (orig).steps) (CheckpointClearHistory.start setup A) +
        𝔼 bits : Coins schedule, tailLoss setup schedule cap A c L bits := by
  let d := depth (orig).steps
  let miss := fun t => CheckpointCappedHistory.occurs setup schedule cap (CheckpointCappedHistory.missed setup)
    d (CheckpointClearHistory.start setup A) t pinned
  have mass := (trim_uniform schedule (Nat.le_of_lt_succ d.isLt) (fun t => if miss t then (1:ℝ) else 0)).trans
    (CheckpointDeployedMass.reached_exact setup schedule cap d _)
  rw [←mass,←expect_add_distrib]
  exact expect_le_expect fun bits _ => on_tape setup schedule cap A c L bits ok

end ProtogaLattice.Exec.IVC.CheckpointRescuedHistory
