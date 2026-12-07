import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Saved

/-! # Capturing the original submitter once for fixed-file replay -/

namespace ProtogaLattice.Exec.IVC.HistoryRawSession
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryRawPath HistoryRawRetry HistoryRawSaved HistoryFoldFork
  HistoryByteSubmission HistoryAddressResume HistoryTableResume HistoryJointOracle HistoryCausalFile
  InteractiveGame OracleComp OracleSpec
open Finset Fintype
open scoped BigOperators
attribute [local irreducible] paths
set_option maxRecDepth 5000

def suspend {α : Type} (targets : Transcript → Bool) : Program α → Program (Program α)
  | .pure x => pure (pure x)
  | .liftBind q next => if targets q.1 then pure (.liftBind q next)
      else .liftBind q fun bs => suspend targets (next bs)

theorem capture {α : Type} (H : Transcript → ℕ → List UInt8) (targets : Transcript → Bool) (A : Program α) :
    evalWithAnswerFn (answer H) (suspend targets A) = (save H targets A).2 ∧
      runLog (answer H) (suspend targets A) = (save H targets A).1 := by
  induction A using OracleComp.inductionOn with
  | pure x => exact ⟨rfl,rfl⟩
  | query_bind q k ih =>
    change evalWithAnswerFn (answer H) (suspend targets (.liftBind q k)) = _ ∧ runLog (answer H) (suspend targets (.liftBind q k)) = _
    simp only [suspend,save_query]
    cases h : targets q.1
    · obtain ⟨out,log⟩ := ih (H q.1 q.2)
      exact ⟨out,congrArg (List.cons (⟨q,H q.1 q.2⟩ : Σ i, HistoryAddressResume.Spec.Range i)) log⟩
    · exact ⟨rfl,rfl⟩

theorem save_map {α β : Type} (H : Transcript → ℕ → List UInt8) (target : Transcript → Bool) (A : Program α) (g : α → β) :
    save H target (g <$> A) = ((save H target A).1,g <$> (save H target A).2) := by
  induction A using OracleComp.inductionOn with
  | pure x => rfl
  | query_bind q k ih =>
    rw [map_bind,save_query,save_query]
    cases h : target q.1 <;> simp [ih,map_bind]

variable (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed)

noncomputable def targets := fun tr => ((HistoryFileSchedule.reads a seed f).map Prod.fst).contains tr

theorem agrees_outside (z : FrontSample × RingTape) (tr : Transcript) (n : ℕ)
    (miss : targets a seed f tr = false) :
    HistoryRawPath.oracle a seed f z.1.val z.2 tr n = (a.lane seed).xof.toFS.oracle tr n := by
  have absent : tr ∉ (HistoryFileSchedule.reads a seed f).map Prod.fst := by simpa [targets] using miss
  simp [HistoryRawPath.oracle,HistoryChallengeSchedule.patch,List.idxOf_eq_length_iff.mpr absent]

open Classical in
noncomputable def original (rest : Submitter a seed) (z : FrontSample × RingTape) : Program Bool := do
  let out ← simulateQ (handler (cache a seed f z.1.val z.2)) (checked a seed rest)
  return out.any fun row => decide (HistoryAdaptiveFork.checkpoint a seed row.1 = HistoryAdaptiveFork.checkpoint a seed f ∧ row.1.running = f.running)

noncomputable def session (slack n : ℕ) (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) :
    Program (Bool × Option (Retry.Bits slack)) := do
  let rest ← suspend (targets a seed f) A
  let hit ← original a seed f rest z
  if hit then
    let out ← trials (trial a seed f slack (witnessProgram a seed rest) (blocksOf z.2)) n rs
    return (true,out)
  else return (false,none)

theorem original_match (z : FrontSample × RingTape) :
    let H := (a.lane seed).xof.toFS.oracle
    let rest := (save H (targets a seed f) A).2
    let G := HistoryRawPath.oracle a seed f z.1.val z.2
    evalWithAnswerFn (answer H) (original a seed f rest z) = rawMatch a seed f A z ∧
      (runLog (answer H) (original a seed f rest z)).length ≤ (runLog (answer G) (checked a seed rest)).length := by
  classical
  intro H rest G
  let cached := cache a seed f z.1.val z.2
  have result := run_cost H cached (checked a seed rest)
  dsimp only at result
  rw [show splice H cached = G from table_oracle H _ _] at result
  have same := (resume H (targets a seed f) A G (agrees_outside a seed f z)).1
  change evalWithAnswerFn (answer G) rest = evalWithAnswerFn (answer G) A at same
  have checkedSame : evalWithAnswerFn (answer G) (checked a seed rest) = evalWithAnswerFn (answer G) (checked a seed A) := by
    simp only [HistoryJointOracle.checked,evalWithAnswerFn_bind,same]
  simp only [original,evalWithAnswerFn_bind,evalWithAnswerFn_pure,runLog_bind,runLog_pure,List.append_nil]
  constructor
  · unfold rawMatch
    rw [← checkedSame,← result.1]
  · exact result.2.le.trans (List.length_filter_le ..)

theorem prefix_charge (z : FrontSample × RingTape) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := HistoryRawPath.oracle a seed f z.1.val z.2
    let S := save H (targets a seed f) A
    S.1.length + (runLog (answer H) (original a seed f S.2 z)).length ≤
      (runLog (answer G) (HistoryJointOracle.checked a seed A)).length := by
  intro H G S
  have replay := resume H (targets a seed f) A G (agrees_outside a seed f z)
  change evalWithAnswerFn (answer G) S.2 = evalWithAnswerFn (answer G) A ∧ runLog (answer G) A = S.1 ++ runLog (answer G) S.2 ∧ _ at replay
  have bound := (original_match a seed f A z).2
  change (runLog (answer H) (original a seed f S.2 z)).length ≤ (runLog (answer G) (HistoryJointOracle.checked a seed S.2)).length at bound
  refine (Nat.add_le_add_left bound _).trans_eq ?_
  simp only [HistoryJointOracle.checked,runLog_bind,List.length_append,replay.1,replay.2.1,Nat.add_assoc]

theorem session_run (slack n : ℕ) (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m)
    (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := HistoryRawPath.oracle a seed f z.1.val z.2
    let P := session a seed f A slack n z rs
    evalWithAnswerFn (answer H) P = (rawMatch a seed f A z,
      evalWithAnswerFn (answer H) (retries a seed f A slack n (saved a seed f A).2 z rs)) ∧
    (runLog (answer H) P).length ≤ (runLog (answer G) (HistoryJointOracle.checked a seed A)).length +
      m * HistoryRawWork.calls a seed f A slack n z rs := by
  intro H G P
  let S := save H (targets a seed f) A
  have captured := capture H (targets a seed f) A
  have initial := original_match a seed f A z
  have start := prefix_charge a seed f A z
  have rest : witnessProgram a seed S.2 = (saved a seed f A).2 := (congrArg Prod.snd (save_map H (targets a seed f) A _)).symm
  have bound := (metered a seed f A slack n cap m budget z rs).2
  simp only [P,session,evalWithAnswerFn_bind,runLog_bind,captured.1,captured.2,List.length_append]
  rw [← show S = save H (targets a seed f) A from rfl]
  have matched : evalWithAnswerFn (answer H) (original a seed f S.2 z) = rawMatch a seed f A z := initial.1
  rw [rest,matched]
  cases hit : rawMatch a seed f A z
  · simpa only [retries,hit,Bool.false_eq_true,ite_false,evalWithAnswerFn_pure,runLog_pure,List.length_nil,Nat.add_zero,
      HistoryRawWork.calls,Nat.mul_zero,true_and] using start
  · simp only [hit,retries,ite_true,evalWithAnswerFn_bind,evalWithAnswerFn_pure,runLog_bind,runLog_pure,List.append_nil,true_and]
    change _ + (_ + _) ≤ _
    rw [← Nat.add_assoc]
    exact Nat.add_le_add start (by simpa only [retries,hit,ite_true] using bound)

open Classical in
theorem session_bound (slack n : ℕ) (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m) :
    let H := (a.lane seed).xof.toFS.oracle
    let P := session a seed f A slack n
    let originalReads := fun z : FrontSample × RingTape => (runLog (answer (HistoryRawPath.oracle a seed f z.1.val z.2))
      (HistoryJointOracle.checked a seed A)).length
    (𝔼 rs, (frequency (fun z => evalWithAnswerFn (answer H) (P z rs) = (true,none)) : ℝ)) ≤
      1/((n:ℝ)+1) + 1/2^slack + 1/2^169 ∧
    (𝔼 rs, 𝔼 z, ((runLog (answer H) (P z rs)).length : ℝ)) ≤
      (𝔼 z, (originalReads z : ℝ)) + m*(1+n*(1/2^slack)+n*(1/2^169)) := by
  intro H P originalReads
  let rerun := retries a seed f A slack n (saved a seed f A).2
  have eq (rs : Retry.Tape (Retry.Bits slack) n) : (fun z => evalWithAnswerFn (answer H) (P z rs) = (true,none)) =
      (fun z => rawMatch a seed f A z = true ∧ (evalWithAnswerFn (answer H) (rerun z rs)).isNone = true) := by
    funext z
    have out := (session_run a seed f A slack n cap m budget z rs).1
    change evalWithAnswerFn (answer H) (P z rs) = (_,evalWithAnswerFn (answer H) (rerun z rs)) at out
    rw [out]
    cases evalWithAnswerFn (answer H) (rerun z rs) <;> simp
  simp_rw [eq]
  refine ⟨(fixed_checkpoint a seed f A slack n cap m budget).1,?_⟩
  have h (rs : Retry.Tape (Retry.Bits slack) n) (z : FrontSample × RingTape) :
      ((runLog (answer H) (P z rs)).length : ℝ) ≤ (originalReads z : ℝ) +
        (m:ℝ)*HistoryRawWork.calls a seed f A slack n z rs := by
    exact_mod_cast (session_run a seed f A slack n cap m budget z rs).2
  refine (expect_le_expect fun rs _ => expect_le_expect fun z _ => h rs z).trans ?_
  simp_rw [expect_add_distrib,← mul_expect]
  rw [Fintype.expect_const]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (HistoryRawWork.uniform_cost a seed f A slack n cap) (by positivity))

end ProtogaLattice.Exec.IVC.HistoryRawSession
