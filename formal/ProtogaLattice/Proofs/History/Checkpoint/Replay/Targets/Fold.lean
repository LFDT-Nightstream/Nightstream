import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Ideal

/-! # Recomputing the reported fold output from metered transcript challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetFold

open OracleComp OracleSpec Math AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointPermutation CheckpointBlockExposure CheckpointBlockWork CheckpointVerifierBudget
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8) (f : File a seed)
local notation "statement" => fileStatement a seed f
local notation "pinned" => CheckpointDeployedWorld.world

noncomputable def result (ch : StackChallenges Params.v1Modulus 2 64 6 25 3) : Option FramedStateHash.Running :=
  if f.folds < (a.lane seed).L ∧ laneHolds (a.lane seed).idx (a.lane seed).bits (a.lane seed).b (a.lane seed).dk.cs f.fresh.2 f.running
    ch.α ch.βlo ch.γ ch.ρ ch.lam f.proof.msgs f.proof.v1 f.proof.v0 f.proof.Y1 f.proof.Y0 = true
  then some (laneOut (a.lane seed).idx (a.lane seed).bits statement ch f.proof) else none

noncomputable def compute : OracleComp PermSpec (Option FramedStateHash.Running) :=
  result a seed f <$> simulateQ (lower a seed) (simulateQ byteCalls (HistoryChallengeSchedule.run (a.lane seed).xof statement f.proof))

theorem calls : (forward (compute a seed f)).QueryBound (33 * rowCost a seed) := by
  rw [compute,forward_map]
  apply RoK.OracleComp.QueryBound.map
  apply mixed_bound
  have metered := verified_file_budget a seed (f,f.witness)
  unfold HistoryJointOracle.check at metered
  rw [simulateQ_map,mapBudget] at metered
  exact metered

theorem deployed : evalWithAnswerFn (answers pinned) (compute a seed f) =
    (a.lane seed).scheme.verify (a.lane seed).scheme.key f.folds f.running f.fresh f.proof := by
  rw [compute,evalWithAnswerFn_map,(mixed a seed pinned _).1,evalWithAnswerFn_simulateQ]
  let H := CheckpointBlockLeaf.leafOracle a seed pinned
  have same : (⟨fun q => evalWithAnswerFn (mixedAnswers H pinned) (byteCalls q)⟩ :
      QueryImpl HistoryAddressResume.Spec Id) = HistoryAddressResume.answer H := by ext q; rfl
  change result a seed f (evalWithAnswerFn (⟨fun q => evalWithAnswerFn (mixedAnswers H pinned) (byteCalls q)⟩ : QueryImpl HistoryAddressResume.Spec Id) (HistoryChallengeSchedule.run (a.lane seed).xof statement f.proof)) = _
  rw [same]
  dsimp only [H]
  rw [CheckpointDeployedWorld.oracle,HistoryChallengeSchedule.run_eq]
  apply Option.ext
  intro v
  have verify := (a.lane seed).scheme_verify_eq_some_iff_holds (by decide) (a.lane seed).scheme.key f.folds f.running f.fresh f.proof v
  dsimp only at verify
  rw [verify]
  have choose {α : Type} (out v : α) (P Q : Prop) [Decidable (P ∧ Q)] :
      (if P ∧ Q then some out else none) = some v ↔ P ∧ Q ∧ v = out := by
    by_cases both : P ∧ Q
    · simp [both,eq_comm]
    · simp [both,← and_assoc]
  unfold result
  exact choose _ _ _ _

open CheckpointTargetCheck LaneCost Protocols.IVC
variable (k : KeyInput) (r : FoldClaim k.lane.types)
local notation "seedBytes" => (List.ofFn (LaneCost.KeyInput.seed k))

noncomputable def check : OracleComp PermSpec Bool :=
  compute k.app seedBytes r >>= fun output => lift (compareOutput k r output)

theorem check_calls : (forward (check k r)).QueryBound (33 * rowCost k.app seedBytes + 330) := by
  rw [check,forward_bind]
  apply (calls k.app seedBytes r).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro output _
  rw [forward_lift]
  exact (compare_calls k r output).mapQuery _

theorem check_deployed : evalWithAnswerFn (answers pinned) (check k r) =
    (CheckpointTargetCheck.check k r).run pinned := by
  rw [check,evalWithAnswerFn_bind,deployed,lift_value]
  rfl

open Kind14History CheckpointTargetCollision CheckpointChosenApplication CheckpointHistoryReplay
variable (z : Seed) (allowance : ℕ)

noncomputable def exceeds (bytes : List Bool) : Prop :=
  ∃ k r, CheckpointTargetCheck.read z bytes = some ⟨k,r⟩ ∧ allowance < 33 * rowCost k.app (List.ofFn k.seed)

noncomputable def checkBytes (bytes : List Bool) : OracleComp PermSpec Bool :=
  match CheckpointTargetCheck.read z bytes with
  | none => pure false
  | some ⟨k,r⟩ => if 33 * rowCost k.app (List.ofFn k.seed) ≤ allowance then check k r else pure false

theorem bytes_calls (bytes : List Bool) : (forward (checkBytes z allowance bytes)).QueryBound (allowance + 330) := by
  unfold checkBytes
  split
  · exact .pure _ _
  next key report _ =>
    split
    next fits => exact (check_calls key report).mono (Nat.add_le_add_right fits _)
    next => exact .pure _ _

theorem bytes_value (bytes : List Bool) : evalWithAnswerFn (answers pinned) (checkBytes z allowance bytes) = true ↔
    wins z bytes ∧ ¬exceeds z allowance bytes := by
  rw [← CheckpointTargetCheck.bits_value]
  unfold checkBytes CheckpointTargetCheck.checkBits exceeds
  cases parsed : CheckpointTargetCheck.read z bytes with
  | none => simp [RoK.OracleComp.run]
  | some pair =>
    rcases pair with ⟨key,report⟩
    dsimp only
    by_cases fits : 33 * rowCost key.app (List.ofFn key.seed) ≤ allowance
    · rw [ite_eq_left fits,check_deployed]
      refine ⟨fun ok => ⟨ok,?_⟩,And.left⟩
      rintro ⟨k,r,eq,tooLarge⟩
      cases eq
      exact (Nat.not_lt_of_ge fits) tooLarge
    · rw [ite_eq_right fits]
      simp only [evalWithAnswerFn_pure,Bool.false_eq_true,false_iff,not_and,not_not]
      exact fun _ => ⟨key,report,rfl,Nat.lt_of_not_ge fits⟩

variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (h : CheckpointCheckedSeeded.Coins limits tries) (attack : Raw)

noncomputable def experiment := program limits caps tries h z attack >>= checkBytes z allowance

theorem experiment_calls (S : ℕ) (bounded : attack.QueryBound S) :
    (forward (experiment z allowance limits caps tries h attack)).QueryBound
      (S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + (allowance + 330)) := by
  rw [experiment,forward_bind]
  exact (program_calls limits caps tries h z attack S bounded).bind
    (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _) fun bytes _ => bytes_calls z allowance bytes

theorem retained :
    let bytes := evalWithAnswerFn (answers pinned) (program limits caps tries h z attack)
    wins z bytes ↔ evalWithAnswerFn (answers pinned) (experiment z allowance limits caps tries h attack) = true ∨
      (wins z bytes ∧ exceeds z allowance bytes) := by
  intro bytes
  rw [experiment,evalWithAnswerFn_bind,bytes_value]
  by_cases over : exceeds z allowance bytes
  · simp only [bytes] at over ⊢
    simp [over]
  · simp only [bytes] at over ⊢
    simp [over]

end ProtogaLattice.Exec.IVC.CheckpointTargetFold
