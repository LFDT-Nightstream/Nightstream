import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Target

/-! # Fold checking at the allowance derived from the original application -/

namespace ProtogaLattice.Exec.IVC.CheckpointRestartAllowance
open Protocols.IVC LaneCost AdaptiveFoldGame Kind14History CheckpointHistoryReplay
  CheckpointRestartTarget CheckpointPermutation CheckpointChosenApplication CheckpointTargetCollision OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (z : Seed) (A : Raw)
local notation "world" => CheckpointDeployedWorld.world
local notation "coins" => CheckpointCheckedSeeded.Coins limits tries

private theorem frame_key (bs tail : List Bool) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode bs = some v) (checked : v.check = some s)
    (k : KeyInput) (f : FoldClaim k.lane.types)
    (parsed : CheckpointTargetCheck.read z (FoldProjectionMachine.frame bs tail) = some ⟨k,f⟩) : s.key z = k := by
  unfold CheckpointTargetCheck.read at parsed
  rw [StageProjection.unframe_frame] at parsed
  change ((Kind14Arguments.encoding.decode bs).bind _) = _ at parsed
  rw [read] at parsed
  change (v.check.bind _) = _ at parsed
  rw [checked] at parsed
  change (((CanonicalStageWire.foldClaim s.app (List.ofFn z)).decode tail).bind _) = _ at parsed
  cases h : (CanonicalStageWire.foldClaim s.app (List.ofFn z)).decode tail with
  | none => rw [h] at parsed; cases parsed
  | some r =>
    rw [h] at parsed
    exact congrArg Sigma.fst (Option.some.inj parsed)

private theorem encoded_fits (bs : List Bool) (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode bs = some v) (checked : v.check = some s)
    (output : Option (FoldClaim (s.key z).lane.types)) (allowance : ℕ)
    (fits : CheckpointSetupFold.foldCalls (s.key z) ≤ allowance) :
    ¬ CheckpointSetupFold.overBudget z allowance ((output.map (fun t =>
        FoldProjectionMachine.frame bs ((CanonicalStageWire.foldClaim s.app (List.ofFn z)).encode t))).getD []) := by
  rintro ⟨k,f,parse,large⟩
  cases output with
  | none =>
    change CheckpointTargetCheck.read z [] = some _ at parse
    have empty : CheckpointTargetCheck.read z [] = none := rfl
    rw [empty] at parse
    cases parse
  | some t =>
    change CheckpointTargetCheck.read z (FoldProjectionMachine.frame bs _) = some _ at parse
    have key := frame_key z bs _ v s read checked k f parse
    rw [key] at fits
    exact Nat.not_lt_of_ge ((CheckpointSetupFold.deployed_calls k f).trans fits) large

theorem fits_submission (s : Submission) (header : Kind14Arguments.decode (A.run world) = some s)
    (allowance : ℕ) (fits : CheckpointSetupFold.foldCalls (s.key z) ≤ allowance) (b : coins) :
    ¬CheckpointSetupFold.overBudget z allowance
      (evalWithAnswerFn (answers world) (CheckpointTargetCollision.program limits caps tries b z A)) := by
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff ..).mp header
  have read := (Kind14Arguments.encoding.canonical ..).2 enc
  rw [CheckpointTargetCollision.program,evalWithAnswerFn_bind,lift_value]
  simp only [selectReport,read,checked,evalWithAnswerFn_map]
  exact encoded_fits z _ _ s read checked _ allowance fits

open scoped Classical BigOperators
open Finset

noncomputable abbrev loss (allowance : ℕ) :=
  accumulate limits caps tries z (fun src S => checkedBound limits caps tries z src allowance S)

theorem along_path (allowance d S : ℕ) (parent : CheckpointInnerPrefix.ready z (A.run world))
    (s : Submission) (header : Kind14Arguments.decode (A.run world) = some s)
    (fits : CheckpointSetupFold.foldCalls (s.key z) ≤ allowance) :
    residual limits caps tries z allowance d A S = loss limits caps tries z allowance d A S := by
  induction d generalizing A s S with
  | zero => rfl
  | succ d ih =>
    have price : stopBound limits caps tries z A allowance S = checkedBound limits caps tries z A allowance S := by
      simp [stopBound,fits_submission limits caps tries z A s header allowance fits]
    rw [CheckpointRestartTarget.residual,accumulate,loss,accumulate,price]
    apply congrArg (fun n : ℝ => CheckpointRestartLoss.replayMass limits caps tries z A + checkedBound limits caps tries z A allowance S + n)
    unfold CheckpointRestartReporter.visits
    apply expect_congr rfl
    intro b _
    split
    · rename_i visit
      obtain ⟨hit,ok⟩ := visit
      obtain ⟨bytes,r,ch,_,_,_,_,_,_,emit,orig,parsed,_,_,_,_,_,_,_,_,_,app,_,_,absent,_⟩ :=
        CheckpointPrefixProducer.emitted_inner limits caps tries z A b parent hit
      cases Option.some.inj (header.symm.trans orig)
      let next := CheckpointPrefixDescent.child limits caps tries z A b
      have out : next.run world = bytes := (CheckpointPrefixDescent.child_value limits caps tries z A b).trans
        (congrArg (fun o => o.getD []) emit)
      have decoded : Kind14Arguments.decode (next.run world) = some ch := out.symm ▸ parsed
      obtain ⟨r,c,h,read,bound,yes⟩ := ok
      cases Option.some.inj (decoded.symm.trans h)
      have key : ch.key z = s.key z := congrArg (fun a => (⟨z,a⟩ : KeyInput)) app
      exact ih next _ ⟨ch,c,decoded,read,bound,yes,absent⟩ ch decoded (key.symm ▸ fits)
    · rfl

noncomputable def applicationAllowance : ℕ :=
  ((Kind14Arguments.decode (A.run world)).map (fun s => CheckpointSetupFold.foldCalls (s.key z))).getD 0

open CheckpointPrimitiveReports (hashBytes vectorBytes)
open CheckpointReachedAccumulator (atDomain)

theorem original_false_bound (S : ℕ) (bad : FalseFile z A) (budget : A.QueryBound S)
    (room : S + (S + ∑ j ∈ range 64, tries j * caps j) + (applicationAllowance z A + 330) ≤ Params.v1Modulus^12) :
    1 ≤ CheckpointRestartLoss.replayMass limits caps tries z A +
      CheckpointPrimitiveReports.chance limits caps tries z A hashBytes (atDomain .state) +
      checkedBound limits caps tries z A (applicationAllowance z A) S +
      CheckpointPrimitiveReports.chance limits caps tries z A vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) := by
  obtain ⟨ready,s,header,_⟩ := CheckpointRestartChain.false_ready z A bad
  let allowance := applicationAllowance z A
  have fits : CheckpointSetupFold.foldCalls (s.key z) ≤ allowance := by simp [allowance,applicationAllowance,header]
  have covered : rate limits caps tries z A ≤
      (𝔼 b : coins, if evalWithAnswerFn (answers world) (CheckpointSetupFold.experiment z allowance limits caps tries b A)
        then (1:ℝ) else 0) := by
    apply expect_le_expect
    intro b _
    by_cases win : wins z (evalWithAnswerFn (answers world) (CheckpointTargetCollision.program limits caps tries b z A))
    · have hit := ((CheckpointSetupFold.retained z allowance limits caps tries b A).mp win).resolve_right
        (fun over => fits_submission limits caps tries z A s header allowance fits b over.2)
      simp [win,hit]
    · simp [win]; split <;> norm_num
  have acc := (frequency_le limits caps tries z A).trans
    (covered.trans (checked_rate limits caps tries z A allowance S budget room))
  have bound := CheckpointRestartLoss.evidence limits caps tries z A ready
  unfold CheckpointRestartLoss.loss at bound
  have later := CheckpointReachedAccumulator.false_frequency limits caps tries z A bad
  obtain ⟨_,submitted,seed,decoded,ok,_⟩ := bad
  cases List.ofFn_injective seed
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  rw [CheckpointReachedAccumulator.hash_split limits caps tries z A v submitted
    ((Kind14Arguments.encoding.canonical _ _).2 enc) checked ok,later] at bound
  linarith only [bound,acc]


theorem original_seeded {Tape : Type} [Fintype Tape] (family : Seed → Tape → Raw) (S : ℕ)
    (budget : ∀ z t, (family z t).QueryBound S)
    (room : ∀ z t, S + (S + ∑ j ∈ range 64, tries j * caps j) +
      (applicationAllowance z (family z t) + 330) ≤ Params.v1Modulus^12) :
    (𝔼 z : Seed, 𝔼 t : Tape, if FalseFile z (family z t) then (1:ℝ) else 0) ≤
      𝔼 z : Seed, 𝔼 t : Tape, (CheckpointRestartLoss.replayMass limits caps tries z (family z t) +
        CheckpointPrimitiveReports.chance limits caps tries z (family z t) hashBytes (atDomain .state) +
        checkedBound limits caps tries z (family z t) (applicationAllowance z (family z t)) S +
        CheckpointPrimitiveReports.chance limits caps tries z (family z t) vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS)) := by
  apply expect_le_expect
  intro u _
  apply expect_le_expect
  intro t _
  split
  next bad => exact original_false_bound limits caps tries u _ S bad (budget u t) (room u t)
  next =>
    have nonneg (enc win) : 0 ≤ CheckpointPrimitiveReports.chance limits caps tries u (family u t) enc win :=
      expect_nonneg fun _ _ => by split <;> norm_num
    have checked := checked_rate limits caps tries u (family u t) _ S (budget u t) (room u t)
    have lower := le_trans (expect_nonneg (fun _ _ => by split <;> norm_num)) checked
    exact add_nonneg (add_nonneg (add_nonneg (CheckpointRestartLoss.replay_nonneg ..) (nonneg ..)) lower) (nonneg ..)

theorem seeded {Tape : Type} [Fintype Tape] (family : Seed → Tape → Raw) (S : ℕ)
    (budget : ∀ z t, (family z t).QueryBound S)
    (room : ∀ u t, FalseFile u (family u t) → ∀ j < 64, let q := S + j * ∑ i ∈ range 64, tries i * caps i
      q + (q + ∑ i ∈ range 64, tries i * caps i) + (applicationAllowance u (family u t)+330) ≤ Params.v1Modulus^12) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (family u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, ((if FalseFile u (family u t) then min 1 (loss limits caps tries u (applicationAllowance u (family u t)) 64 (family u t) S) else 0) +
        CheckpointRestartReporter.success limits caps tries u hashBytes (atDomain .state) 64 (family u t) +
        CheckpointRestartReporter.success limits caps tries u vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) 64 (family u t)) := by
  apply (CheckpointRestartReporter.seeded_false_residual limits caps tries family).trans
  apply expect_le_expect
  intro u _
  apply expect_le_expect
  intro t _
  apply add_le_add_left
  apply add_le_add_left
  unfold CheckpointRestartReporter.falseResidual
  by_cases bad : FalseFile u (family u t)
  · simp only [ite_eq_left bad]
    obtain ⟨ready,s,header,_⟩ := CheckpointRestartChain.false_ready u _ bad
    let allowance := applicationAllowance u (family u t)
    have fits : CheckpointSetupFold.foldCalls (s.key u) ≤ allowance := by simp [allowance,applicationAllowance,header]
    exact min_le_min_left _ ((residual_le limits caps tries u (family u t) allowance 64 S ready (budget u t)
      (room u t bad)).trans_eq (along_path limits caps tries u (family u t) allowance 64 S ready s header fits))
  · simp [bad]

end ProtogaLattice.Exec.IVC.CheckpointRestartAllowance
