import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Uniform

/-! # Capturing the accepted original byte run and replaying from its first affected read -/

namespace ProtogaLattice.Exec.IVC.CheckpointCapture

open AdaptiveFoldGame HistoryFoldCollision HistoryJointOracle HistoryByteSubmission
open HistoryAdaptiveFork.ChosenFile (File Submission)
open HistoryAddressResume OracleComp OracleSpec

theorem last_prefixes (st : Transcript) (cs : List Transcript) :
    ((HistoryAddressPrefixes.prefixes st cs).getLast?.getD st) = st ++ cs.flatten := by
  induction cs generalizing st with
  | nil => simp [HistoryAddressPrefixes.prefixes]
  | cons x xs ih =>
    rw [HistoryAddressPrefixes.prefixes,List.getLast?_cons]
    simpa only [List.flatten_cons,List.append_assoc,Option.getD_some] using ih (st++x)

theorem last_of_length {α : Type} (xs : List α) (fallback value : α) (len : xs.length = 33)
    (last : xs.getLast?.getD fallback = value) : xs.getLast? = some value := by
  cases h : xs.getLast? with
  | none =>
    have empty := List.getLast?_eq_none_iff.mp h
    rw [empty] at len; contradiction
  | some x => rw [h] at last; exact congrArg some last

variable (a : Application) (seed : List UInt8)

theorem addresses_last (f : File a seed) :
    (HistoryRawRoute.addresses a seed f).getLast? = some (HistoryAdaptiveFork.checkpoint a seed f) := by
  let st := laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)
  let cs := HistoryAddressPrefixes.blocks (ℓ₂ := 3) f.proof
  have same : HistoryRawRoute.addresses a seed f = HistoryAddressPrefixes.prefixes st cs :=
    HistoryAddressPrefixes.chart_prefixes _ _ _
  have len : (HistoryRawRoute.addresses a seed f).length = 33 :=
    (List.length_map (f := Prod.fst)).trans (HistoryFileSchedule.schedule a seed f).2.1
  have full : HistoryAdaptiveFork.checkpoint a seed f = st ++ cs.flatten := CheckpointObserved.final_ops _ _ _
  have last := last_prefixes st cs
  rw [← same,← full] at last
  exact last_of_length _ _ _ len last

def lastAddress (log : QueryLog Spec) : Option Transcript := log.getLast?.map (fun e => e.1.1)

theorem observed_last (H : Transcript → ℕ → List UInt8) (A : Submitter a seed) (row : Submission a seed)
    (got : evalWithAnswerFn (answer H) A = some row) :
    lastAddress (runLog (answer H) (checked a seed A)) = some (HistoryAdaptiveFork.checkpoint a seed row.1) := by
  have keys := congrArg (List.map Prod.fst) (verifier_reads a seed H A row got)
  rw [List.map_append] at keys
  have endLog := congrArg List.getLast? keys
  rw [List.getLast?_append,show ((HistoryFileSchedule.reads a seed row.1).map Prod.fst).getLast? = _ from addresses_last a seed row.1] at endLog
  simpa only [List.getLast?_map,Option.map_map,Option.some_or,lastAddress,Function.comp_def] using endLog

def observation {β : Type} (r : Option β × QueryLog Spec) : Option (Transcript × β) := do
  let x ← r.1
  let observed ← lastAddress r.2
  return (observed,x)

noncomputable def capture (A : Submitter a seed) := observation <$> (checked a seed A).withQueryLog

theorem capture_law (H : Transcript → ℕ → List UInt8) (A : Submitter a seed) :
    let impl := answer H
    let original := checked a seed A
    evalWithAnswerFn impl (capture a seed A) =
      (evalWithAnswerFn impl original).map (fun row => (HistoryAdaptiveFork.checkpoint a seed row.1,row)) ∧
    runLog impl (capture a seed A) = runLog impl original := by
  intro impl original
  simp only [capture,evalWithAnswerFn_map,evalWithAnswerFn_withQueryLog,runLog_map,runLog_withQueryLog]
  refine ⟨?_,rfl⟩
  change observation (evalWithAnswerFn impl original,runLog impl original) = _
  cases got : evalWithAnswerFn impl original with
  | none => rfl
  | some row =>
    have hit := observed_last a seed H A row (((returned a seed H A row).1 got).1)
    change lastAddress (runLog impl original) = _ at hit
    simp [observation,hit]

def resumeLog {α : Type} (target : Transcript → Bool) (log : QueryLog Spec) (A : OracleComp Spec α) :
    Option (OracleComp Spec α) :=
  match A with
  | .pure x => some (pure x)
  | .liftBind q next =>
    if target q.1 then some (.liftBind q next)
    else match log with
      | [] => none
      | e :: tail => if e.1 = q then resumeLog target tail (next e.2) else none
termination_by log.length

theorem resumeLog_eq {α : Type} (target : Transcript → Bool) (H : Transcript → ℕ → List UInt8) (A : OracleComp Spec α) :
    resumeLog target (runLog (answer H) A) A = some (save H target A).2 := by
  induction A using OracleComp.inductionOn with
  | pure x =>
    rw [save_pure,runLog_pure]
    change resumeLog target [] (.pure x) = some (.pure x)
    rw [resumeLog.eq_def]
    rfl
  | query_bind q next ih =>
    rw [runLog_query_bind,save_query]
    change resumeLog target _ (.liftBind q next) = _
    rw [resumeLog]
    cases h : target q.1
    · simp only [Bool.false_eq_true,ite_false,ite_true]
      exact ih (H q.1 q.2)
    · rfl

def target (observed tr : Transcript) := (CheckpointObserved.addrs observed).contains tr

theorem agrees (H : Transcript → ℕ → List UInt8) (observed : Transcript) (x : HistoryRawPayload.Input)
    (tr : Transcript) (n : ℕ) (outside : target observed tr = false) :
    splice H (CheckpointObserved.lookup observed x) tr n = H tr n := by
  have absent : tr ∉ CheckpointObserved.addrs observed := by simpa [target] using outside
  simp [splice,CheckpointObserved.lookup,absent]

noncomputable def branch {α : Type} (observed : Transcript) (x : HistoryRawPayload.Input)
    (log : QueryLog Spec) (A : OracleComp Spec α) : OracleComp Spec (Option α) :=
  match resumeLog (target observed) log A with
  | none => pure none
  | some rest => some <$> simulateQ (handler (CheckpointObserved.lookup observed x)) rest

theorem branch_law {α : Type} (H : Transcript → ℕ → List UInt8) (observed : Transcript) (x : HistoryRawPayload.Input)
    (A : OracleComp Spec α) :
    let table := CheckpointObserved.lookup observed x
    let G := splice H table
    let log := runLog (answer H) A
    let prior := log.takeWhile (fun e => !target observed e.1.1)
    let run := branch observed x log A
    evalWithAnswerFn (answer H) run = some (evalWithAnswerFn (answer G) A) ∧
      runLog (answer G) A = prior ++ (runLog (answer G) A).drop prior.length ∧
      runLog (answer H) run = ((runLog (answer G) A).drop prior.length).filterMap (CheckpointObserved.uncached H table) := by
  intro table G log prior run
  obtain ⟨same,logs,prefixEq⟩ := resume H (target observed) A G (agrees H observed x)
  let rest := (save H (target observed) A).2
  have suffix : (runLog (answer G) A).drop prior.length = runLog (answer G) rest := by
    rw [logs,prefixEq,List.drop_left]
  have resumeCall : run = some <$> simulateQ (handler table) rest := by
    unfold run branch log
    rw [resumeLog_eq]
  rw [resumeCall,evalWithAnswerFn_map,runLog_map,suffix]
  exact ⟨congrArg some ((run_cost H table rest).1.trans same),logs.trans (congrArg (· ++ runLog (answer G) rest) prefixEq),CheckpointObserved.replay_log H table rest⟩

noncomputable def originalReplay (A : Submitter a seed) (x : HistoryRawPayload.Input) :
    HistoryByteSubmission.Program (Option (Submission a seed × Option (Submission a seed))) := do
  let result ← (checked a seed A).withQueryLog
  match observation result with
  | none => return none
  | some (observed,row) =>
    let out ← branch observed x result.2 (checked a seed A)
    return some (row,out.join)

theorem captured (H : Transcript → ℕ → List UInt8) (A : Submitter a seed) (row : Submission a seed)
    (got : evalWithAnswerFn (answer H) (checked a seed A) = some row) :
    observation (evalWithAnswerFn (answer H) (checked a seed A),runLog (answer H) (checked a seed A)) =
      some (HistoryAdaptiveFork.checkpoint a seed row.1,row) := by
  have result := (capture_law a seed H A).1
  simp only [capture,evalWithAnswerFn_map,evalWithAnswerFn_withQueryLog] at result
  rw [result,got]; rfl

theorem original_branch (A : Submitter a seed) (row : Submission a seed) (x : HistoryRawPayload.Input)
    (got : evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle) (checked a seed A) = some row) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := HistoryRawPath.oracle a seed row.1 x.1 x.2
    let tr := HistoryAdaptiveFork.checkpoint a seed row.1
    let A' := checked a seed A
    let log := runLog (answer H) A'
    let prior := log.takeWhile (fun e => !target tr e.1.1)
    let run := originalReplay a seed A x
    evalWithAnswerFn (answer H) run = some (row,evalWithAnswerFn (answer G) A') ∧
      runLog (answer G) A' = prior ++ (runLog (answer G) A').drop prior.length ∧
      runLog (answer H) run = log ++ ((runLog (answer G) A').drop prior.length).filterMap
        (CheckpointObserved.uncached H (CheckpointObserved.lookup tr x)) := by
  intro H G tr A' log prior run
  have same : splice H (CheckpointObserved.lookup tr x) = G := by
    funext q n
    exact (one_read H (CheckpointObserved.lookup tr x) (q,n)).1.symm.trans
      (CheckpointObserved.read a seed row.1 tr x q n rfl).1
  obtain ⟨value,preserved,reads⟩ := branch_law H tr x A'
  rw [same] at value preserved reads
  have raw := captured a seed H A row got
  change observation (evalWithAnswerFn (answer H) A',log) = some (tr,row) at raw
  have first : evalWithAnswerFn (answer H) A'.withQueryLog = (evalWithAnswerFn (answer H) A',log) :=
    evalWithAnswerFn_withQueryLog _ _
  have originalLog : runLog (answer H) A'.withQueryLog = log := runLog_withQueryLog _ _
  unfold run originalReplay
  change evalWithAnswerFn _ (A'.withQueryLog >>= _) = _ ∧ _ ∧ runLog _ (A'.withQueryLog >>= _) = _
  simp only [evalWithAnswerFn_bind,runLog_bind,first,originalLog,raw,evalWithAnswerFn_pure,runLog_pure,
    List.append_nil]
  exact ⟨congrArg (fun ans => some (row,Option.join ans)) value,preserved,congrArg (log ++ ·) reads⟩

theorem rejected (H : Transcript → ℕ → List UInt8) (A : Submitter a seed) (x : HistoryRawPayload.Input)
    (miss : evalWithAnswerFn (answer H) (checked a seed A) = none) :
    evalWithAnswerFn (answer H) (originalReplay a seed A x) = none ∧
      runLog (answer H) (originalReplay a seed A x) = runLog (answer H) (checked a seed A) := by
  simp [originalReplay,evalWithAnswerFn_bind,runLog_bind,observation,miss]

end ProtogaLattice.Exec.IVC.CheckpointCapture
