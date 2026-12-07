import ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Address

/-! # Checking a reported fold with one permutation for setup, statement digests and challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointSetupFold
open OracleComp OracleSpec Math LaneCost AdaptiveFoldGame HistoryFoldCollision Protocols.IVC
  CheckpointTargetCheck CheckpointBlockExposure CheckpointPermutation
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput) (f : FoldClaim k.lane.types)
local notation "seed" => (List.ofFn (KeyInput.seed k))
local notation "pinned" => CheckpointDeployedWorld.world

private noncomputable def schedule (pp : FramedStateHash.Words) (hash : List (Fin Params.v1Modulus)) :=
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn pp)}
  let xof := {k.lane.xof with digest := fun _ => Duplex.bytesOfElems hash}
  HistoryChallengeSchedule.run xof st f.proof

noncomputable def compute : OracleComp PermSpec (Option FramedStateHash.Running) := do
  let pp ← lift (Kind14RetryProgram.keyWords k)
  let acc ← lift (digest f.running)
  CheckpointTargetFold.result k.app seed f <$>
    simulateQ (lower k.app seed) (simulateQ byteCalls (schedule k f pp acc))

private theorem schedule_pinned :
    schedule k f k.lane.ppElems ((digest f.running).run pinned) =
      HistoryChallengeSchedule.run k.lane.xof (fileStatement k.app seed f) f.proof := by
  let st := fileStatement k.app seed f
  have h : Duplex.bytesOfElems ((digest f.running).run pinned) = k.lane.xof.digest f.running :=
    (CheckpointPhysicalReport.digest_deployed k.app seed f.running).symm
  unfold schedule
  have initial : {st with pp := Duplex.bytesOfElems (List.ofFn k.lane.ppElems)} = st := rfl
  change HistoryChallengeSchedule.run _ {st with pp := _} _ = _
  rw [initial]
  unfold HistoryChallengeSchedule.run
  have same : laneStatementTranscript (fun _ => Duplex.bytesOfElems ((digest f.running).run pinned)) st =
      laneStatementTranscript k.lane.xof.digest st := by
    unfold laneStatementTranscript laneStatementAbsorbs
    change _ = ([_,_,("acc/digest",k.lane.xof.digest f.running),_,] ++ _).foldl _ _
    rw [h]
  rw [same]

theorem deployed : evalWithAnswerFn (answers pinned) (compute k f) =
    k.lane.scheme.verify k.lane.scheme.key f.folds f.running f.fresh f.proof := by
  rw [compute,evalWithAnswerFn_bind,lift_value,Kind14RetryProgram.key_value,evalWithAnswerFn_bind,lift_value,schedule_pinned]
  exact CheckpointTargetFold.deployed k.app seed f

open CheckpointBlockWork CheckpointVerifierBudget

def foldCalls := Kind14RetryProgram.keyCalls k + 165 + 33 * rowCost k.app seed

private theorem lift_length {α : Type} (p : Block → Block) (A : RoK.OracleComp Block Block α) :
    (runLog (answers p) (lift A)).length = (A.trace p).length := by
  simpa only [List.length_map] using congrArg List.length (lift_trace p A)

private theorem log_length {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) :
    ((forward A).trace (RoK.PermQuery.answer p)).length = (runLog (answers p) A).length := by
  simpa only [List.length_map] using congrArg List.length (forward_trace p A)

theorem deployed_calls : (runLog (answers pinned) (compute k f)).length ≤ foldCalls k := by
  rw [compute,runLog_bind,lift_value,Kind14RetryProgram.key_value,runLog_bind,lift_value,schedule_pinned,
    List.length_append,List.length_append,lift_length,lift_length]
  have count := trace_bound (RoK.PermQuery.answer pinned) (CheckpointTargetFold.calls k.app seed f)
  rw [log_length] at count
  have key := trace_bound pinned (Kind14RetryProgram.key_calls k)
  have acc := trace_bound pinned (digest_calls f.running)
  change _ + (_ + (runLog (answers pinned) (CheckpointTargetFold.compute k.app seed f)).length) ≤ _
  unfold foldCalls
  omega

noncomputable def limited (allowance : ℕ) :=
  CheckpointPairFuel.cutoff allowance (CheckpointPairOracle.lower (forward (compute k f)))

attribute [local irreducible] compute in
theorem limited_run (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (allowance : ℕ) :
    (limited k f allowance).run p =
      if (runLog (answers p) (compute k f)).length ≤ allowance then evalWithAnswerFn (answers p) (compute k f) else none := by
  let raw := CheckpointPairOracle.lower (forward (compute k f))
  have law := CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered (compute k f))
  have count : (raw.trace p).length = (runLog (answers p) (compute k f)).length := by
    rw [show (raw.trace p).length = _ from law.2,forward_trace,List.length_map]
  unfold limited
  split
  next fits =>
    have small : (raw.trace p).length ≤ allowance := count.trans_le fits
    exact (CheckpointPairFuel.cutoff_value p allowance raw small).trans (law.1.trans (forward_run p _))
  next large =>
    have large' : allowance < (raw.trace p).length := (Nat.lt_of_not_ge large).trans_eq count.symm
    exact CheckpointCappedStage.exhausted p allowance raw large'

theorem limited_deployed (allowance : ℕ) (fits : foldCalls k ≤ allowance) :
    (limited k f allowance).run pinned = k.lane.scheme.verify k.lane.scheme.key f.folds f.running f.fresh f.proof := by
  rw [limited_run,ite_eq_left ((deployed_calls k f).trans fits),deployed]

noncomputable def check (allowance : ℕ) : Kind14RetryProgram.Program Bool :=
  (limited k f allowance).bind (compareOutput k f)

theorem check_calls (allowance : ℕ) : (check k f allowance).QueryBound (allowance + 330) :=
  (CheckpointPairFuel.cutoff_bound allowance _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    fun out _ => compare_calls k f out

theorem check_deployed (allowance : ℕ) (fits : foldCalls k ≤ allowance) :
    (check k f allowance).run pinned = (CheckpointTargetCheck.check k f).run pinned := by
  rw [check,RoK.OracleComp.run_bind,limited_deployed k f allowance fits]
  rfl

noncomputable def cost := (runLog (answers pinned) (compute k f)).length

theorem checked_exact (allowance : ℕ) : (check k f allowance).run pinned = true ↔
    (CheckpointTargetCheck.check k f).run pinned = true ∧ cost k f ≤ allowance := by
  let raw := CheckpointPairOracle.lower (forward (compute k f))
  have law := CheckpointPairOracle.lower_law pinned (CheckpointPairOracle.of_lowered (compute k f))
  have len : (raw.trace pinned).length = cost k f := law.2.trans (log_length pinned (compute k f))
  rw [check,RoK.OracleComp.run_bind,limited]
  by_cases fits : cost k f ≤ allowance
  · rw [CheckpointPairFuel.cutoff_value _ _ _ (len ▸ fits),law.1,forward_run,deployed]
    exact ⟨fun h => ⟨h,fits⟩,And.left⟩
  · rw [CheckpointCappedStage.exhausted pinned allowance raw (len ▸ Nat.lt_of_not_ge fits)]
    simp [compareOutput,fits]

open Kind14History CheckpointChosenApplication CheckpointHistoryReplay CheckpointTargetCollision
variable (z : Seed) (allowance : ℕ)

noncomputable def bytesCheck (bs : List Bool) : Kind14RetryProgram.Program Bool :=
  match CheckpointTargetCheck.read z bs with
  | none => .pure false
  | some ⟨k,f⟩ => check k f allowance

def overBudget (bs : List Bool) : Prop :=
  ∃ k f, CheckpointTargetCheck.read z bs = some ⟨k,f⟩ ∧ allowance < cost k f

theorem bytes_calls (bs : List Bool) : (bytesCheck z allowance bs).QueryBound (allowance + 330) := by
  unfold bytesCheck
  split
  · exact .pure _ _
  next key file _ => exact check_calls key file allowance

theorem bytes_value (bs : List Bool) : (bytesCheck z allowance bs).run pinned = true ↔
    wins z bs ∧ ¬overBudget z allowance bs := by
  rw [← CheckpointTargetCheck.bits_value]
  unfold bytesCheck CheckpointTargetCheck.checkBits overBudget
  cases parsed : CheckpointTargetCheck.read z bs with
  | none => simp [RoK.OracleComp.run]
  | some pair =>
    rcases pair with ⟨key,report⟩
    dsimp only
    rw [checked_exact,and_congr_right_iff]
    intro _
    constructor
    · intro fits ⟨k,f,eq,large⟩
      cases eq
      exact Nat.not_lt_of_ge fits large
    · intro safe
      exact Nat.le_of_not_gt fun large => safe ⟨key,report,rfl,large⟩

variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (h : CheckpointCheckedSeeded.Coins limits tries) (attack : Raw)

noncomputable def experiment := program limits caps tries h z attack >>= fun bs => lift (bytesCheck z allowance bs)

theorem experiment_calls (S : ℕ) (bounded : attack.QueryBound S) :
    (forward (experiment z allowance limits caps tries h attack)).QueryBound
      (S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + (allowance + 330)) := by
  rw [experiment,forward_bind]
  apply (program_calls limits caps tries h z attack S bounded).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bs _
  rw [forward_lift]
  exact (bytes_calls z allowance bs).mapQuery _

theorem retained :
    let bs := evalWithAnswerFn (answers pinned) (program limits caps tries h z attack)
    wins z bs ↔ evalWithAnswerFn (answers pinned) (experiment z allowance limits caps tries h attack) = true ∨
      (wins z bs ∧ overBudget z allowance bs) := by
  intro bs
  rw [experiment,evalWithAnswerFn_bind,lift_value,bytes_value]
  by_cases over : overBudget z allowance bs <;> simp only [bs] at over ⊢ <;> simp [over]

open CheckpointTargetIdeal

private theorem evidence (p : Equiv.Perm Block) (bs : List Bool) (hit : (bytesCheck z allowance bs).run p = true) :
    DigestEvidence p (bytesCheck z allowance bs) := by
  unfold bytesCheck at *
  split at hit
  next => contradiction
  next key file _ =>
    unfold check at hit ⊢
    rw [RoK.OracleComp.run_bind] at hit
    obtain ⟨u,v,ne,eq,logged⟩ := compared_pair p key file _ hit
    refine ⟨u,v,ne,eq,fun e he => ?_⟩
    rw [RoK.OracleComp.trace_bind]
    exact List.mem_append_right _ (logged e he)

open scoped Classical in
theorem ideal (S : ℕ) (bounded : attack.QueryBound S)
    (room : S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + (allowance + 330) ≤ Params.v1Modulus^12) :
    let N := S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + (allowance + 330)
    ((Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p)
      (experiment z allowance limits caps tries h attack) = true).card : ℚ) / (Fintype.card Block).factorial ≤
      ((N^2 + N : ℕ) : ℚ) / (Params.v1Modulus^4 - 1 : ℕ) +
      RoK.permEscapeSum (fun i => i*Params.v1Modulus^12) (Fintype.card Block) 0 N := by
  exact evidence_bound (program limits caps tries h z attack) (bytesCheck z allowance) (evidence z allowance) _
    (experiment_calls z allowance limits caps tries h attack S bounded) room

end ProtogaLattice.Exec.IVC.CheckpointSetupFold
