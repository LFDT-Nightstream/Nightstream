import ProtogaLattice.Proofs.History.Checkpoint.Bytes

/-! # Joint verifier and retry accounting for a checkpoint fixed before the first path draw -/

namespace ProtogaLattice.Exec.IVC.HistoryJointOracle

open OracleSpec OracleComp AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  HistoryCausalFile HistoryByteSubmission HistoryAddressResume HistoryCheckpointBytes

attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 5000
variable (a : Application) (seed : List UInt8)

noncomputable def decision (f : File a seed) (w : HistoryCheckpointGame.W a seed)
    (ch : StackChallenges Params.v1Modulus 2 64 6 25 3) : Bool :=
  let X := a.lane seed
  let st := fileStatement a seed f
  decide (f.folds < X.L) &&
    laneHolds X.idx X.bits 2 X.dk.cs st.state st.acc ch.α ch.βlo ch.γ ch.ρ ch.lam f.proof.msgs f.proof.v1 f.proof.v0 f.proof.Y1 f.proof.Y0 &&
    laneDecide X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) (laneOut X.idx X.bits st ch f.proof) w

theorem decision_iff (f : File a seed) (w : HistoryCheckpointGame.W a seed) (X : LaneHash Params.v1Modulus 2 64 17 6 19 4 3 1) :
    decision a seed f w (laneChallenges X (fileStatement a seed f) f.proof) = true ↔ checkedUnder a seed X f w := by
  let lane := a.lane seed
  let st := fileStatement a seed f
  let ch := laneChallenges X st f.proof
  have enc := decodeStackProof_encodeStackProof (by decide : Params.v1Modulus ≤ 2^64) f.proof
  simp only [decision,Bool.and_eq_true,decide_eq_true_eq]
  constructor
  · rintro ⟨⟨cap,holds⟩,opened⟩
    exact ⟨_, (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mpr ⟨cap,f.proof,enc,holds,rfl⟩,opened⟩
  · rintro ⟨out,ok,opened⟩
    obtain ⟨cap,π,decoded,holds,hout⟩ := (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp ok
    obtain rfl := Option.some.inj (enc.symm.trans decoded)
    subst out
    exact ⟨⟨cap,holds⟩,opened⟩

noncomputable def check (row : Submission a seed) : Program Bool :=
  decision a seed row.1 row.2 <$> HistoryChallengeSchedule.run (a.lane seed).xof (fileStatement a seed row.1) row.1.proof

noncomputable def checked (A : Submitter a seed) : Submitter a seed := do
  let some row ← A | return none
  if ← check a seed row then return some row else return none

theorem checked_row (H : Transcript → ℕ → List UInt8) (row : Submission a seed) :
    evalWithAnswerFn (answer H) (check a seed row) = true ↔
      checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof H) row.1 row.2 := by
  let X := LaneReplyFork.withOracle (a.lane seed).xof H
  have run := HistoryChallengeSchedule.run_eq X (fileStatement a seed row.1) row.1.proof
  rw [LaneReplyFork.withOracle_reads] at run
  rw [check,evalWithAnswerFn_map]
  change decision a seed row.1 row.2 (evalWithAnswerFn (answer H) (HistoryChallengeSchedule.run X _ _)) = true ↔ _
  rw [run]
  exact decision_iff a seed row.1 row.2 X

theorem returned (H : Transcript → ℕ → List UInt8) (A : Submitter a seed) (row : Submission a seed) :
    evalWithAnswerFn (answer H) (checked a seed A) = some row ↔
      evalWithAnswerFn (answer H) A = some row ∧ checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof H) row.1 row.2 := by
  simp only [checked,evalWithAnswerFn_bind]
  cases raw : evalWithAnswerFn (answer H) A with
  | none => simp
  | some fw =>
    simp only [evalWithAnswerFn_bind]
    cases yes : evalWithAnswerFn (answer H) (check a seed fw)
    · simp
      rintro rfl h
      exact Bool.false_ne_true (yes.symm.trans ((checked_row a seed H fw).2 h))
    · simp
      rintro rfl
      exact (checked_row a seed H fw).1 yes

open InteractiveGame HistoryPathFeed HistoryAdaptiveFork in
theorem path_checked (f : File a seed) (y : ↥paths) (A : Submitter a seed) (row : Submission a seed) :
    let X := pathHash a seed f y.val
    let impl := answer X.toFS.oracle
    evalWithAnswerFn impl (checked a seed A) = some row ↔
      evalWithAnswerFn impl A = some row ∧ checkedUnder a seed X row.1 row.2 := by
  intro X impl
  have same : LaneReplyFork.withOracle (a.lane seed).xof X.toFS.oracle = X := by
    unfold X pathHash
    rw [LaneReplyFork.withOracle_reads]
  exact (returned a seed X.toFS.oracle A row).trans (by rw [same])

theorem verifier_reads (H : Transcript → ℕ → List UInt8) (A : Submitter a seed) (row : Submission a seed)
    (raw : evalWithAnswerFn (answer H) A = some row) :
    (runLog (answer H) (checked a seed A)).map (fun e => e.1) =
      (runLog (answer H) A).map (fun e => e.1) ++ HistoryFileSchedule.reads a seed row.1 := by
  have finalLog (b : Bool) : runLog (answer H) (if b then pure (some row) else pure none) = [] := by cases b <;> rfl
  rw [checked,runLog_bind,raw]
  simp only [runLog_bind,finalLog,check,runLog_map,List.append_nil,List.map_append]
  apply congrArg (List.append _)
  exact HistoryChallengeSchedule.run_addresses (a.lane seed).xof (fileStatement a seed row.1) row.1.proof H (fun _ _ => [])

open HistoryPathFeed InteractiveGame Fintype Finset
open scoped BigOperators
attribute [local irreducible] paths

open Classical in
noncomputable def matching (f : File a seed) (A : Submitter a seed) (y : ↥paths) : Bool :=
  (evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) (checked a seed A)).any
    (fun row => decide (HistoryAdaptiveFork.checkpoint a seed row.1 = HistoryAdaptiveFork.checkpoint a seed f ∧ row.1.running = f.running))

theorem matching_iff (f : File a seed) (A : Submitter a seed) (y : ↥paths) :
    matching a seed f A y = true ↔ matched a seed f A y := by
  classical
  have any {β : Type} (o : Option β) (test : β → Bool) : o.any test = true ↔ ∃ b, o = some b ∧ test b = true := by
    cases o <;> simp
  rw [matching,any]
  constructor
  · rintro ⟨⟨g,w⟩,out,h⟩
    obtain ⟨got,ok⟩ := (path_checked a seed f y A (g,w)).mp out
    obtain ⟨atRequest,same⟩ := of_decide_eq_true h
    exact ⟨g,w,got,atRequest,ok,same⟩
  · rintro ⟨g,w,got,atRequest,ok,same⟩
    exact ⟨(g,w),(path_checked a seed f y A _).mpr ⟨got,ok⟩,decide_eq_true ⟨atRequest,same⟩⟩

noncomputable def originalMass (f : File a seed) (A : Submitter a seed) (slack : ℕ) : ℝ :=
  𝔼 bits, if matching a seed f A (Retry.draw slack bits) then 1 else 0

theorem mass_le (f : File a seed) (A : Submitter a seed) (cap : f.folds < 64) (slack : ℕ) :
    originalMass a seed f A slack ≤ 1 - Retry.rejects (byteAccepts a seed f (witnessProgram a seed A) ∘ Retry.draw slack) := by
  classical
  have add : originalMass a seed f A slack + Retry.rejects (byteAccepts a seed f (witnessProgram a seed A) ∘ Retry.draw slack) ≤ 1 := by
    unfold originalMass Retry.rejects
    rw [← expect_add_distrib,← Fintype.expect_const (ι := Retry.Bits slack) (1 : ℝ)]
    apply expect_le_expect
    intro bits _
    cases yes : matching a seed f A (Retry.draw slack bits)
    · simp only [Bool.false_eq_true,ite_false,zero_add]
      split <;> norm_num
    · have pass := matched_passes a seed f A cap _ ((matching_iff a seed f A _).mp yes)
      simp [Function.comp_apply,pass]
  linarith

theorem weighted_exhaustion {r : ℝ} (lo : 0 ≤ r) (hi : r ≤ 1) (n : ℕ) :
    (1-r) * r^n ≤ 1/((n:ℝ)+1) := by
  have sumBound (j : ℕ) : ((j:ℝ)+1)*r^j ≤ Retry.calls r (j+1) := by
    induction j with
    | zero => simp [Retry.calls]
    | succ j ih =>
      rw [Retry.calls,pow_succ,Nat.cast_succ]
      have h := mul_le_mul_of_nonneg_left ih lo
      nlinarith [show r^(j+1) ≤ 1 from pow_le_one₀ lo hi,show r^j*r = r^(j+1) from (pow_succ ..).symm]
  apply (le_div_iff₀ (by positivity)).mpr
  have h := mul_le_mul_of_nonneg_right (sumBound n) (sub_nonneg.mpr hi)
  rw [Retry.calls_times_success] at h
  nlinarith [pow_nonneg lo (n+1)]

theorem weighted_retries {p r e : ℝ} (p0 : 0 ≤ p) (lo : 0 ≤ r) (succ : p ≤ 1-r) (he : 0 ≤ e) (n : ℕ) :
    p * (r^n + e * Retry.calls r n) ≤ 1/((n:ℝ)+1) + e ∧ p * Retry.calls r n ≤ 1 := by
  have hi : r ≤ 1 := by linarith
  have cost : p * Retry.calls r n ≤ 1 := calc
    _ ≤ (1-r) * Retry.calls r n := mul_le_mul_of_nonneg_right succ (Retry.calls_nonneg lo _)
    _ = 1-r^n := (mul_comm ..).trans (Retry.calls_times_success r n)
    _ ≤ 1 := by linarith [pow_nonneg lo n]
  refine ⟨?_,cost⟩
  have stop := (mul_le_mul_of_nonneg_right succ (pow_nonneg lo n)).trans (weighted_exhaustion lo hi n)
  have charge := mul_le_mul_of_nonneg_left cost he
  linarith only [stop,show p * (r^n + e * Retry.calls r n) = p*r^n + e*(p*Retry.calls r n) by ring,charge]

theorem aligned_cost (f : File a seed) (A : Submitter a seed) (cap : f.folds < 64) (slack n : ℕ) :
    let p := originalMass a seed f A slack
    let r := Retry.rejects (byteAccepts a seed f (witnessProgram a seed A) ∘ Retry.draw slack)
    let plan := replayPlan a seed (fun _ => witnessProgram a seed A)
    p * pathLoss a seed plan slack n f ≤ 1/((n:ℝ)+1) + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) ∧
      p * Retry.calls r n ≤ 1 := by
  intro p r plan
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have p0 : 0 ≤ p := expect_nonneg fun _ _ => by split <;> norm_num
  have succ : p ≤ 1 - r := mass_le a seed f A cap slack
  rw [show pathLoss a seed plan slack n f = _ from replay_loss a seed f _ cap slack n]
  exact weighted_retries p0 lo succ (by positivity) n

end ProtogaLattice.Exec.IVC.HistoryJointOracle
