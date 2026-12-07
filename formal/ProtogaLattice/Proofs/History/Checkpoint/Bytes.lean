import ProtogaLattice.Proofs.History.Submission.ByteSubmission
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Codec
import ProtogaLattice.Proofs.History.Extraction.Stages.Coverage

/-! # Recovering the proof and verifier inputs from a shared fold checkpoint -/

namespace ProtogaLattice.Exec.IVC.HistoryCheckpointBytes

set_option maxRecDepth 5000

def absorbed (tr : Transcript) := tr.filterMap fun op => if op.kind = .absorb then some op.payload else none

theorem absorb (tr : Transcript) (label : String) (bs : List UInt8) :
    absorbed (tr.absorb label bs) = absorbed tr ++ [bs] := by simp [absorbed,Transcript.absorb]

theorem squeeze (H : Transcript → ℕ → List UInt8) (tr : Transcript) (l : String) (k : UInt8) (c n : ℕ) :
    absorbed (tr.squeeze H l k c n).2 = absorbed tr := by simp [absorbed,Transcript.squeeze]

theorem rounds {q r : ℕ} [NeZero q] (H : Transcript → ℕ → List UInt8) (tr : Transcript) (bs : List (List UInt8)) :
    absorbed (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr bs).2 = absorbed tr ++ bs := by
  induction bs generalizing tr with
  | nil => simp [scRounds]
  | cons b bs ih => simp only [scRounds,ih,squeeze,absorb,List.append_assoc,List.cons_append,List.nil_append]

def proofBytes (w : ℕ) (tr : Transcript) := ((absorbed tr).drop (if w = 0 then 4 else 5)).flatten

theorem statement {q r N κ l m s t u w : ℕ} [NeZero q]
    (X : LaneHash q r N κ l m s t u) (st : LaneStatement q r N κ l m s t u w) :
    (absorbed (laneStatementTranscript X.digest st)).length = if w = 0 then 4 else 5 := by
  unfold laneStatementTranscript laneStatementAbsorbs
  split <;> rfl

open AdaptiveFoldGame HistoryAdaptiveFork HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
variable (a : Application) (seed : List UInt8) (f : File a seed)

theorem checkpoint_rows :
    absorbed (checkpoint a seed f) =
      absorbed (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)) ++
        (f.proof.roundBytes ++ [f.proof.valueBytes,f.proof.claimBytes,RqC.encodeVec f.proof.F]) := by
  unfold checkpoint LaneFinalFork.before
  rw [show ∀ tr : Transcript, absorbed (tr ++ [LaneFinalFork.request]) = absorbed tr from
    fun tr => by simp [absorbed,LaneFinalFork.request]]
  simp only [squeeze,absorb,laneRoundsT,rounds,List.append_assoc,List.cons_append,List.nil_append]

theorem readback :
    proofBytes (a.lane seed).dk.cs.w (checkpoint a seed f) = encodeStackProof f.proof := by
  rw [proofBytes,checkpoint_rows]
  rw [← statement (a.lane seed).xof (fileStatement a seed f),List.drop_left]
  simp only [List.flatten_append,List.flatten_cons,List.flatten_nil,List.append_nil,
    StackProof.roundBytes,StackProof.valueBytes,StackProof.claimBytes,encodeStackProof,encodeFn,List.append_assoc]

theorem same_proof (g : File a seed) (atRequest : checkpoint a seed f = checkpoint a seed g) : f.proof = g.proof := by
  have enc := congrArg (proofBytes (a.lane seed).dk.cs.w) atRequest
  rw [readback,readback] at enc
  exact Option.some.inj (by
    rw [← decodeStackProof_encodeStackProof (by decide : Params.v1Modulus ≤ 2^64) f.proof,
      ← decodeStackProof_encodeStackProof (by decide : Params.v1Modulus ≤ 2^64) g.proof,enc])

def statementRows (w : ℕ) (tr : Transcript) := (absorbed tr).take (if w = 0 then 4 else 5)

theorem statement_rows :
    statementRows (a.lane seed).dk.cs.w (checkpoint a seed f) =
      (laneStatementAbsorbs (a.lane seed).xof.digest (fileStatement a seed f)).map Prod.snd := by
  rw [statementRows,checkpoint_rows]
  rw [← statement (a.lane seed).xof (fileStatement a seed f),List.take_left]
  unfold laneStatementTranscript laneStatementAbsorbs
  split <;> rfl

theorem same_inputs {g : File a seed} (atRequest : checkpoint a seed f = checkpoint a seed g)
    (left : f.folds < 64) (right : g.folds < 64) :
    f.folds = g.folds ∧ f.fresh = g.fresh ∧
      (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running := by
  obtain ⟨digest,fresh⟩ := checkpoint_commitments a seed f g atRequest
  have eq := congrArg (statementRows (a.lane seed).dk.cs.w) atRequest
  rw [statement_rows,statement_rows] at eq
  simp only [laneStatementAbsorbs,List.map_cons,fileStatement,
    List.cons_append,List.nil_append,List.cons.injEq] at eq
  have index := congrArg wordValue eq.2.1
  rw [wordValue_wordBytes,wordValue_wordBytes,
    Nat.mod_eq_of_lt (lt_trans left (by decide)),Nat.mod_eq_of_lt (lt_trans right (by decide))] at index
  refine ⟨index,Prod.ext fresh ?_,digest⟩
  by_cases empty : (a.lane seed).dk.cs.w = 0
  · funext i
    have := i.isLt
    change i.val < (a.lane seed).dk.cs.w + (a.lane seed).dk.cs.w at this
    omega
  · have last := eq.2.2.2.2
    simp only [empty,ite_false,List.map_cons,List.map_nil,List.cons.injEq,and_true] at last
    apply LaneCost.VerifierCompact.encodeFn_injective (enc := fun x : Fin Params.v1Modulus => wordBytes 8 x.val)
      (fun x y h => Fin.ext (by simpa only [wordValue_wordBytes_val (by decide : Params.v1Modulus ≤ 2^64)] using congrArg wordValue h))
      (length_wordBytes 8 ·) _ last

open InteractiveGame HistoryPathFeed HistoryByteSubmission HistoryCausalFile HistoryAddressResume OracleComp

attribute [local instance] Circuit.fact_nonSquare_v1

def checkedUnder (X : LaneHash Params.v1Modulus 2 64 17 6 19 4 3 1) (g : File a seed) (w : HistoryCheckpointGame.W a seed) : Prop :=
  let lane := a.lane seed
  ∃ out, laneFsVerify X lane.dk.cs 2 lane.L lane.idx lane.bits (fileStatement a seed g)
    (encodeStackProof g.proof) = some out ∧ (a.relation seed).running (g.folds+1) out.1 w

theorem same_verification {g : File a seed} (atRequest : HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g)
    (left : f.folds < 64) (X : LaneHash Params.v1Modulus 2 64 17 6 19 4 3 1) (w : HistoryCheckpointGame.W a seed)
    (accept : checkedUnder a seed X g w) :
    checkedUnder a seed X f w ∨
      (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) := by
  have right : g.folds < 64 := by
    obtain ⟨out,verify,_⟩ := accept
    exact ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp verify).1
  obtain ⟨idx,fresh,digest⟩ := same_inputs a seed f atRequest left right
  by_cases same : f.running = g.running
  · left
    have proof := same_proof a seed f g atRequest
    rcases f with ⟨fi,fr,ff,fp,fo,fw⟩
    rcases g with ⟨gi,gr,gf,gp,go,gw⟩
    cases idx
    cases fresh
    cases same
    cases proof
    exact accept
  · exact Or.inr ⟨same,digest⟩

attribute [local irreducible] paths

def matched (A : Submitter a seed) (y : ↥paths) : Prop :=
  let X := pathHash a seed f y.val
  ∃ g w, evalWithAnswerFn (answer X.toFS.oracle) A = some (g,w) ∧
    HistoryAdaptiveFork.checkpoint a seed g = HistoryAdaptiveFork.checkpoint a seed f ∧
    checkedUnder a seed X g w ∧ g.running = f.running

theorem matched_passes (A : Submitter a seed) (left : f.folds < 64) (y : ↥paths)
    (hit : matched a seed f A y) :
    byteAccepts a seed f (witnessProgram a seed A) y = true := by
  obtain ⟨g,w,returned,request,ok,running⟩ := hit
  have good := (same_verification a seed f request.symm left _ w ok).resolve_right (fun h => h.1 running.symm)
  apply (submitted_check a seed A f y).2
  simp only [returned,Option.map_some,Option.getD_some]
  exact good

open Classical in
noncomputable def missedReplays (A : Submitter a seed) (slack : ℕ) : ℝ :=
  Retry.rejects (fun bits => decide (matched a seed f A (Retry.draw slack bits)))

theorem rejection_le (A : Submitter a seed) (left : f.folds < 64) (slack : ℕ) :
    Retry.rejects (byteAccepts a seed f (witnessProgram a seed A) ∘ Retry.draw slack) ≤ missedReplays a seed f A slack := by
  classical
  apply Finset.expect_le_expect
  intro bits _
  by_cases hit : matched a seed f A (Retry.draw slack bits)
  · simp [hit,matched_passes a seed f A left _ hit]
  · simp only [hit,decide_false,Bool.false_eq_true,ite_false]
    split <;> norm_num

theorem submitter_replay {g : File a seed} {w : HistoryCheckpointGame.W a seed} (A : Submitter a seed)
    (left : f.folds < 64) (y : ↥paths)
    (returned : evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) A = some (g,w))
    (atRequest : HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g)
    (accept : checkedUnder a seed (pathHash a seed f y.val) g w) :
    byteAccepts a seed f (witnessProgram a seed A) y = true ∨
      (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) := by
  refine (same_verification a seed f atRequest left _ w accept).imp_left ?_
  intro good
  apply (submitted_check a seed A f y).2
  simp only [returned,Option.map_some,Option.getD_some]
  exact good

open MeasureTheory HistoryCheckpointGame
open scoped ENNReal
attribute [local instance] HistoryAdaptiveFork.ChosenFile.measure

noncomputable def retryLoss (ρ : ℝ) (slack n : ℕ) :=
  ρ^n + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * Retry.calls ρ n

open Classical in
noncomputable def missedLoss (A : Submitter a seed) (k slack n : ℕ) (raw : RawTrace a seed k) : ℝ≥0∞ :=
  match raw.1 with
  | some row => if verified a seed k row then
      ENNReal.ofReal (retryLoss (missedReplays a seed row.file A slack) slack n) else 0
  | none => 0

noncomputable def meanMissedLoss (A : Submitter a seed) (k slack n : ℕ) : ℝ≥0∞ := by
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  exact ∫⁻ raw, missedLoss a seed A k slack n raw ∂𝒟[(afterSubmit a seed k (simulateQ (blockReader a seed) A)).withQueryLog]

theorem stage (A : Submitter a seed) (k slack n m : ℕ) (τ : ℝ≥0∞) :
    let submit := simulateQ (blockReader a seed) A
    let plan := replayPlan a seed (fun _ => witnessProgram a seed A)
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanMissedLoss a seed A k slack n := by
  intro submit plan
  refine (HistoryByteSubmission.stage a seed A k slack n m τ).trans (add_le_add le_rfl ?_)
  apply lintegral_mono
  rintro ⟨_|row,log⟩
  · rfl
  · by_cases ok : verified a seed k row
    · have le := rejection_le a seed row.file A (verified_depth a seed row.file row.words ok.1) slack
      have lo : 0 ≤ Retry.rejects (byteAccepts a seed row.file (witnessProgram a seed A) ∘ Retry.draw slack) :=
        Finset.expect_nonneg fun _ _ => by split <;> norm_num
      simp only [byteLoss,missedLoss,ok,ite_true,retryLoss]
      exact ENNReal.ofReal_le_ofReal (add_le_add (pow_le_pow_left₀ lo le n)
        (mul_le_mul_of_nonneg_left (calls_mono lo le n) (by positivity)))
    · simp [byteLoss,missedLoss,ok]

end ProtogaLattice.Exec.IVC.HistoryCheckpointBytes
