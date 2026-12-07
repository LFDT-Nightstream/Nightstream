import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Chain

/-! # One primitive reporter following a tape of checked history restarts -/

namespace ProtogaLattice.Exec.IVC.CheckpointRestartReporter
open Protocols.IVC AdaptiveFoldGame Kind14History CheckpointHistoryReplay CheckpointPermutation Finset
open HistoryAdaptiveFork.ChosenFile
open CheckpointChosenApplication (Evidence Raw FalseFile)
open CheckpointPrimitiveReports (hashBytes vectorBytes chance pairEncoding)
open CheckpointReachedAccumulator (atDomain)
open CheckpointPrefixDescent (child)
open CheckpointBlockExposure (forward)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (z : Seed)
local notation "world" => CheckpointDeployedWorld.world
local notation "O" => RoK.PermQuery.answer world
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

private def follows : HashDomain → Bool
  | .state => false
  | .accumulator => true

def again : Option Evidence → Bool
  | some ⟨_,.inl p⟩ => follows p.domain
  | _ => false

noncomputable def scan : (d : ℕ) → Raw → Retry.Tape coins d → RoK.SelectedCheckpoint.Program Block (Option Evidence)
  | 0,_,_ => pure none
  | d+1,A,(b,rest) => (forward (CheckpointCheckedSeeded.report z schedule cap attempts A b)).bind fun e =>
      if again e then scan d (child schedule cap attempts z A b) rest else .pure e

theorem calls (d : ℕ) (A : Raw) (t : Retry.Tape coins d) (S : ℕ) (budget : A.QueryBound S) :
    let N := ∑ j ∈ range 64, attempts j * cap j
    (scan schedule cap attempts z d A t).QueryBound (d * (2*S + d*N + 330)) := by
  let N := ∑ j ∈ range 64, attempts j * cap j
  induction d generalizing A S with
  | zero => exact .pure _ _
  | succ d ih =>
    let cost := d * (2*(S+N) + d*N + 330)
    have total : S + ((S+N)+330) + cost = (d+1)*(2*S+(d+1)*N+330) := by dsimp only [cost]; ring
    obtain ⟨b,rest⟩ := t
    dsimp only
    rw [←total,scan]
    apply RoK.OracleComp.QueryBound.bind (CheckpointCheckedSeeded.calls z schedule cap attempts A S budget b)
      (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro e _
    split
    · exact ih _ rest _ (CheckpointPrefixDescent.child_calls schedule cap attempts z A b S budget)
    · exact .pure _ _

private theorem tag (e : Option Evidence) (p : SpongePair) (read : pairEncoding.decode (hashBytes e) = some p) :
    again e = (follows p.domain) := by
  cases e with
  | none => cases read
  | some e =>
    obtain ⟨k,h|v⟩ := e
    · have decoded := (pairEncoding.canonical _ h).2 rfl
      cases Option.some.inj (decoded.symm.trans read)
      rfl
    · cases read

private theorem state_stops (e : Option Evidence) (win : atDomain .state (List.ofFn z) (hashBytes e)) : again e = false := by
  obtain ⟨_,p,read,domain⟩ := win
  rw [tag e p read,domain]; rfl

private theorem vector_stops (e : Option Evidence) (win : vectorWin (List.ofFn z) (vectorBytes e)) : again e = false := by
  cases e with
  | none => rfl
  | some e =>
    obtain ⟨k,p|v⟩ := e
    · have len := seeded_solution_length _ _ win
      contradiction
    · rfl

variable (encode : Option Evidence → List Bool) (win : List UInt8 → List Bool → Prop)
noncomputable def program (d : ℕ) (A : Raw) (t : Retry.Tape coins d) :=
  encode <$> scan schedule cap attempts z d A t

theorem program_calls (d : ℕ) (A : Raw) (t : Retry.Tape coins d) (S : ℕ) (budget : A.QueryBound S) :
    let N := ∑ j ∈ range 64, attempts j * cap j
    (program schedule cap attempts z encode d A t).QueryBound (d * (2*S + d*N + 330)) :=
  (calls schedule cap attempts z d A t S budget).map

noncomputable def success (d : ℕ) (A : Raw) : ℝ :=
  𝔼 t : Retry.Tape coins d, if win (List.ofFn z) ((program schedule cap attempts z encode d A t).run O) then 1 else 0

noncomputable def visits (A : Raw) (f : Raw → ℝ) : ℝ :=
  𝔼 b : coins, if CheckpointRestartChain.accumulator schedule cap attempts z A b ∧
      CheckpointInnerPrefix.eligible z ((child schedule cap attempts z A b).run world) then
    f (child schedule cap attempts z A b) else 0

private theorem step (stops : ∀ e, win (List.ofFn z) (encode e) → again e = false) (d : ℕ) (A : Raw) :
    chance schedule cap attempts z A encode win +
      visits schedule cap attempts z A (success schedule cap attempts z encode win d) ≤
    success schedule cap attempts z encode win (d+1) A := by
  unfold chance visits
  rw [←expect_add_distrib,success,Retry.mean_step]
  simp only [program,RoK.OracleComp.run_map]
  apply expect_le_expect; intro b _
  let e := (forward (CheckpointCheckedSeeded.report z schedule cap attempts A b)).run O
  simp only [CheckpointPrimitiveReports.program,RoK.OracleComp.run_map]
  change (if win (List.ofFn z) (encode e) then (1:ℝ) else 0) + _ ≤ _
  have hit_tag (hit : CheckpointRestartChain.accumulator schedule cap attempts z A b) : again e = true := by
    obtain ⟨_,p,read,domain⟩ := hit
    simp only [CheckpointPrimitiveReports.program,RoK.OracleComp.run_map] at read
    rw [tag e p read,domain]; rfl
  by_cases more : again e = true
  · have no : ¬win (List.ofFn z) (encode e) := fun h => Bool.noConfusion (more.symm.trans (stops e h))
    simp only [scan,RoK.OracleComp.run_bind,show (forward (CheckpointCheckedSeeded.report z schedule cap attempts A b)).run O = e from rfl,more,ite_true,ite_eq_right no,zero_add]
    split
    · simp only [success,program,RoK.OracleComp.run_map,le_refl]
    · exact expect_nonneg fun _ _ => by split <;> norm_num
  · have closed : ¬(CheckpointRestartChain.accumulator schedule cap attempts z A b ∧ CheckpointInnerPrefix.eligible z ((child schedule cap attempts z A b).run world)) :=
      fun h => more (hit_tag h.1)
    simp only [scan,RoK.OracleComp.run_bind,show (forward (CheckpointCheckedSeeded.report z schedule cap attempts A b)).run O = e from rfl,ite_eq_right more,
      ite_eq_right closed,RoK.OracleComp.run_pure',Fintype.expect_const,add_zero,le_refl]

noncomputable def residual : ℕ → Raw → ℝ
  | 0,_ => 0
  | d+1,A => CheckpointRestartLoss.replayMass schedule cap attempts z A +
    𝔼 b : coins, if CheckpointRestartChain.accumulator schedule cap attempts z A b then
      let next := child schedule cap attempts z A b
      if CheckpointInnerPrefix.eligible z (next.run world) then residual d next else 1
    else 0

theorem covered (d : ℕ) (A : Raw) :
    CheckpointRestartChain.loss schedule cap attempts z d A ≤ residual schedule cap attempts z d A +
      success schedule cap attempts z hashBytes (atDomain .state) d A + success schedule cap attempts z vectorBytes vectorWin d A := by
  induction d generalizing A with
  | zero =>
    have pos (enc test) : 0 ≤ success schedule cap attempts z enc test 0 A := expect_nonneg fun _ _ => by split <;> norm_num
    exact add_nonneg (add_nonneg le_rfl (pos ..)) (pos ..)
  | succ d ih =>
    have state := step schedule cap attempts z hashBytes (atDomain .state) (state_stops z) d A
    have vec := step schedule cap attempts z vectorBytes vectorWin (vector_stops z) d A
    rw [CheckpointRestartChain.loss,residual]
    suffices tails : (𝔼 b : coins, if CheckpointRestartChain.accumulator schedule cap attempts z A b then
        let next := child schedule cap attempts z A b
        if CheckpointInnerPrefix.eligible z (next.run world) then CheckpointRestartChain.loss schedule cap attempts z d next else 1
      else 0) ≤ (𝔼 b : coins, if CheckpointRestartChain.accumulator schedule cap attempts z A b then
        let next := child schedule cap attempts z A b
        if CheckpointInnerPrefix.eligible z (next.run world) then residual schedule cap attempts z d next else 1
      else 0) + visits schedule cap attempts z A (success schedule cap attempts z hashBytes (atDomain .state) d) +
          visits schedule cap attempts z A (success schedule cap attempts z vectorBytes vectorWin d) by linarith
    unfold visits; rw [←expect_add_distrib,←expect_add_distrib]
    apply expect_le_expect; intro b _
    dsimp only
    by_cases hit : CheckpointRestartChain.accumulator schedule cap attempts z A b
    · by_cases ok : CheckpointInnerPrefix.eligible z ((child schedule cap attempts z A b).run world)
      · simpa only [hit,ok,and_self,ite_true] using ih (child schedule cap attempts z A b)
      · simp [hit,ok]
    · simp [hit]

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, (residual schedule cap attempts u 64 (attack u t) +
        success schedule cap attempts u hashBytes (atDomain .state) 64 (attack u t) +
        success schedule cap attempts u vectorBytes vectorWin 64 (attack u t)) :=
  (CheckpointRestartChain.seeded schedule cap attempts attack).trans
    (expect_le_expect fun u _ => expect_le_expect fun t _ => covered schedule cap attempts u 64 (attack u t))

noncomputable def falseResidual (A : Raw) : ℝ :=
  if FalseFile z A then min 1 (residual schedule cap attempts z 64 A) else 0

theorem false_residual_bound (A : Raw) :
    (if FalseFile z A then (1:ℝ) else 0) ≤ falseResidual schedule cap attempts z A +
      success schedule cap attempts z hashBytes (atDomain .state) 64 A +
      success schedule cap attempts z vectorBytes vectorWin 64 A := by
  have pos (enc test) : 0 ≤ success schedule cap attempts z enc test 64 A :=
    expect_nonneg fun _ _ => by split <;> norm_num
  unfold falseResidual
  split
  · rename_i bad
    rw [←min_add_add_right, ←min_add_add_right, le_min_iff]
    exact ⟨by linarith only [pos hashBytes (atDomain .state),pos vectorBytes vectorWin],
      (CheckpointRestartChain.false_loss schedule cap attempts z _ bad).trans (covered schedule cap attempts z 64 _)⟩
  · rw [zero_add]
    exact add_nonneg (pos ..) (pos ..)

theorem seeded_false_residual {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, (falseResidual schedule cap attempts u (attack u t) +
        success schedule cap attempts u hashBytes (atDomain .state) 64 (attack u t) +
        success schedule cap attempts u vectorBytes vectorWin 64 (attack u t)) :=
  expect_le_expect fun u _ => expect_le_expect fun t _ => false_residual_bound schedule cap attempts u (attack u t)

end ProtogaLattice.Exec.IVC.CheckpointRestartReporter
