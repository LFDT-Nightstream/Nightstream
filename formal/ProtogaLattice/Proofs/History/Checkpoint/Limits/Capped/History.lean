import ProtogaLattice.Proofs.History.Checkpoint.Limits.Capped.Stage
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.History
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.HistoryLoss

/-! # Replaying a reached history with an additive primitive-call cap at each fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointCappedHistory
open AdaptiveFoldGame CheckpointReachedPair CheckpointBlockWork CheckpointBlockChosen
  CheckpointHistoryReplay HistoryChainSoundness InitialHistoryRecord AdaptiveChildStage
  LaneCost Protocols.IVC Finset Fintype
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput) (schedule : ℕ → Limits) (cutoff : ℕ → ℕ)
local notation "seed" => List.ofFn setup.seed

def finishBound : ℕ → ℕ → ℕ
  | 0,S => S
  | d+1,S => finishBound d (S+cutoff d)

theorem finishBound_eq (d S : ℕ) :
    finishBound cutoff d S = S + ∑ j ∈ range d, cutoff j := by
  induction d generalizing S with
  | zero => simp [finishBound]
  | succ d ih =>
    rw [finishBound, ih, sum_range_succ]
    omega

noncomputable def finish : (d : ℕ) → Stage setup → Tapes schedule d → Stage setup
  | 0,stage,_ => stage
  | d+1,stage,(bits,rest) =>
    finish d (CheckpointCappedStage.next setup (schedule d) stage (cutoff d) bits) rest

theorem finish_budget (d : ℕ) (stage : Stage setup) (S : ℕ) (coins : Tapes schedule d)
    (budget : MixedBound stage S) :
    MixedBound (finish setup schedule cutoff d stage coins) (finishBound cutoff d S) := by
  induction d generalizing stage S with
  | zero => exact budget
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    exact ih _ _ rest (CheckpointCappedStage.next_budget setup (schedule d) stage S (cutoff d) bits budget)

theorem total_calls (d : ℕ) (stage : Stage setup) (S : ℕ) (coins : Tapes schedule d)
    (budget : MixedBound stage S) : MixedBound (finish setup schedule cutoff d stage coins) (S + ∑ j ∈ range d, cutoff j) := by
  rw [←finishBound_eq]
  exact finish_budget setup schedule cutoff d stage S coins budget

def Event := (c : Limits) → Stage setup → ℕ → c.Tape → World → Prop

noncomputable def occurs (event : Event setup) :
    (d : ℕ) → Stage setup → Tapes schedule d → World → Prop
  | 0,_,_,_ => False
  | d+1,stage,(bits,rest),p =>
    event (schedule d) stage (cutoff d) bits p ∨ occurs event d
      (CheckpointCappedStage.next setup (schedule d) stage (cutoff d) bits) rest p

def rejected : Event setup := fun c stage _ bits p => CheckpointHistoryReplay.rejected setup c stage bits p

abbrev missed : Event setup := CheckpointCappedStage.Miss setup

theorem terminal_at (d : ℕ) (stage : Stage setup) (coins : Tapes schedule d) (p : World)
    (start : Invariant d (stateAt setup stage p))
    (checked : ¬occurs setup schedule cutoff (rejected setup) d stage coins p)
    (recovered : ¬occurs setup schedule cutoff (missed setup) d stage coins p) :
    let final := stateAt setup (finish setup schedule cutoff d stage coins) p
    ∃ result, final.2.2 = .done result ∧ Reached setup.app seed final.2.1 (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation seed) final.2.1 := by
  induction d generalizing stage with
  | zero =>
    exact CheckpointHistoryReplay.terminal setup schedule 0 stage coins p start (fun h => h) (fun h => h)
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    have opened := CheckpointCappedStage.step_opens setup (schedule d) stage (cutoff d) bits p (d+1) start
      (fun h => checked (Or.inl h)) (fun h => recovered (Or.inl h))
    apply ih _ rest _ (fun h => checked (Or.inr h)) (fun h => recovered (Or.inr h))
    rw [CheckpointCappedStage.next_value]
    exact HistoryChainSoundness.next start opened

theorem deployed_no_rejected (d : ℕ) (stage : Stage setup) (coins : Tapes schedule d) :
    ¬occurs setup schedule cutoff (rejected setup) d stage coins CheckpointDeployedWorld.world := by
  induction d generalizing stage with
  | zero => exact id
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    rintro (⟨f,_,ok,bad⟩ | more)
    · exact bad (CheckpointDeployedWorld.checked setup.app seed f ok)
    · exact ih _ rest more

theorem terminal (d : ℕ) (stage : Stage setup) (coins : Tapes schedule d)
    (start : Invariant d (stateAt setup stage CheckpointDeployedWorld.world))
    (recovered : ¬occurs setup schedule cutoff (missed setup) d stage coins CheckpointDeployedWorld.world) :
    let final := stateAt setup (finish setup schedule cutoff d stage coins) CheckpointDeployedWorld.world
    ∃ result, final.2.2 = .done result ∧ Reached setup.app seed final.2.1 (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation seed) final.2.1 :=
  terminal_at setup schedule cutoff d stage coins CheckpointDeployedWorld.world start
    (deployed_no_rejected setup schedule cutoff d stage coins) recovered

theorem same_claim (d : ℕ) (stage : Stage setup) (coins : Tapes schedule d) (p : World) :
    (stateAt setup (finish setup schedule cutoff d stage coins) p).2.1 = (stateAt setup stage p).2.1 := by
  induction d generalizing stage with
  | zero => rfl
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    simp only [finish]
    refine (ih _ rest).trans ?_
    have state := CheckpointCappedStage.next_value setup (schedule d) stage (cutoff d) bits p
    have pair := eq_of_heq (Sigma.mk.inj state).2
    have same := congrArg (fun x : State setup => x.1) pair
    simpa only [stateAt,advance,PhysicalPendingUpdate.recordUpdate] using same

attribute [local irreducible] finish in
/-- An accepted original clear claim has a valid terminal result if all required replays
succeed at the deployed world. The result can be an opening or a permitted break. -/
theorem deployed (A : CheckpointClearHistory.Producer setup) (coins : Tapes schedule 64)
    (accepted : clearAccepts setup.app seed
      (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world))
    (recovered : ¬occurs setup schedule cutoff (missed setup) 64 (CheckpointClearHistory.start setup A)
      coins CheckpointDeployedWorld.world) :
    let claim := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let final := stateAt setup (finish setup schedule cutoff 64 (CheckpointClearHistory.start setup A) coins)
      CheckpointDeployedWorld.world
    ∃ result, final.2.2 = .done result ∧ Reached setup.app seed claim (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation seed) claim := by
  let p := CheckpointDeployedWorld.world
  have within := ClearVerifierDepth.accepted_steps setup.app seed _ accepted
  have inv := HistoryChainSoundness.initial ⟨setup,CheckpointClearHistory.original setup A p⟩ within accepted
  rw [← CheckpointClearHistory.start_value] at inv
  obtain ⟨result,done,reached,valid⟩ := terminal setup schedule cutoff 64 _ coins inv recovered
  have same := same_claim setup schedule cutoff 64 (CheckpointClearHistory.start setup A) coins p
  have initial := congrArg Prod.fst (eq_of_heq (Sigma.mk.inj (CheckpointClearHistory.start_value setup A p)).2)
  have original := same.trans initial
  change _ = CheckpointClearHistory.original setup A p at original
  exact ⟨result,done,original ▸ reached,original ▸ valid⟩

variable (stageLoss : Limits → Stage setup → ℕ → ℕ → ℝ)

noncomputable def totalWith : (d : ℕ) → Stage setup → ℕ → ℝ
  | 0,_,_ => 0
  | d+1,stage,S => stageLoss (schedule d) stage S (cutoff d) +
      𝔼 bits, totalWith d (CheckpointCappedStage.next setup (schedule d) stage (cutoff d) bits) (S+cutoff d)

open scoped Classical in
theorem cumulative_with
    (valid : ∀ c stage S L, MixedBound stage S →
      (𝔼 p : World, 𝔼 bits : c.Tape, if missed setup c stage L bits p then (1:ℝ) else 0) ≤ stageLoss c stage S L)
    (d : ℕ) (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d,
      if occurs setup schedule cutoff (missed setup) d stage tape p then (1:ℝ) else 0) ≤
        totalWith setup schedule cutoff stageLoss d stage S := by
  classical
  induction d generalizing stage S with
  | zero => simp [occurs,totalWith]
  | succ d ih =>
    let advance := fun b => CheckpointCappedStage.next setup (schedule d) stage (cutoff d) b
    let atRoot := fun p b => if missed setup (schedule d) stage (cutoff d) b p then (1:ℝ) else 0
    let below := fun p b r => if occurs setup schedule cutoff (missed setup) d (advance b) r p then (1:ℝ) else 0
    have point (p : World) (b : (schedule d).Tape) (r : Tapes schedule d) :
        (if occurs setup schedule cutoff (missed setup) (d+1) stage (b,r) p then (1:ℝ) else 0) ≤
          atRoot p b + below p b r := by
      by_cases h : missed setup (schedule d) stage (cutoff d) b p
      · have hit : occurs setup schedule cutoff (missed setup) (d+1) stage (b,r) p := Or.inl h
        simp [hit,atRoot,h,below]
        split <;> norm_num
      · by_cases l : occurs setup schedule cutoff (missed setup) d (advance b) r p
        · have hit : occurs setup schedule cutoff (missed setup) (d+1) stage (b,r) p := Or.inr l
          simp [hit,atRoot,h,below,l]
        · have no : ¬ occurs setup schedule cutoff (missed setup) (d+1) stage (b,r) p := fun e => e.elim h l
          simp [no,atRoot,h,below,l]
    have all := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun b _ =>
      expect_le_expect (s := univ) fun r _ => point p b r
    simp only [expect_add_distrib,Fintype.expect_const] at all
    simp_rw [CheckpointHistoryLoss.tape_split schedule]
    apply all.trans
    change _ ≤ stageLoss (schedule d) stage S (cutoff d) +
      𝔼 b, totalWith setup schedule cutoff stageLoss d (advance b) (S+cutoff d)
    apply add_le_add (valid (schedule d) stage S (cutoff d) budget)
    rw [expect_comm]
    exact expect_le_expect fun b _ =>
      ih (advance b) (S+cutoff d) (CheckpointCappedStage.next_budget setup (schedule d) stage S (cutoff d) b budget)

noncomputable abbrev total := totalWith setup schedule cutoff (CheckpointCappedStage.stageCharge setup)

open scoped Classical in
theorem cumulative (d : ℕ) (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d,
      if occurs setup schedule cutoff (missed setup) d stage tape p then (1:ℝ) else 0) ≤
        total setup schedule cutoff d stage S :=
  cumulative_with setup schedule cutoff (CheckpointCappedStage.stageCharge setup)
    (CheckpointCappedStage.stage_bound setup) d stage S budget

end ProtogaLattice.Exec.IVC.CheckpointCappedHistory
