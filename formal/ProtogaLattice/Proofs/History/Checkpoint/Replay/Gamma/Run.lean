import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Fork

/-! # Retrying gamma from the original logged byte-oracle execution -/

namespace ProtogaLattice.Exec.IVC.CheckpointGammaRun

open AdaptiveFoldGame HistoryFoldCollision HistoryByteSubmission HistoryAddressResume HistoryJointOracle
  CheckpointGamma CheckpointSupport CheckpointGammaFork OracleSpec OracleComp
open HistoryAdaptiveFork.ChosenFile (Submission)

variable (a : Application) (seed : List UInt8)

def lookup (log : QueryLog Spec) (addr : Transcript) (width : ℕ := 16) : Option (List UInt8) :=
  (log.find? (fun e => e.1 == (addr,width))).map fun e => e.2

theorem gamma_read (f : HistoryAdaptiveFork.ChosenFile.File a seed) :
    (HistoryFileSchedule.reads a seed f)[2]? = some (HistoryReplayGammaLimit.address a seed f,16) := by
  have fst := CheckpointGamma.stage a seed f
  have snd := congrArg (fun xs : List ℕ => xs[2]?) (HistoryChallengeSchedule.chart_sizes
    (a.lane seed).xof (fileStatement a seed f) f.proof)
  change ((HistoryFileSchedule.reads a seed f).map Prod.snd)[2]? = some 16 at snd
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[2]? = _ at fst
  rw [List.getElem?_map] at snd fst
  generalize (HistoryFileSchedule.reads a seed f)[2]? = result at fst snd ⊢
  cases result with
  | none => simp only [Option.map_none,reduceCtorEq] at fst
  | some q =>
    simp only [Option.map_some,Option.some.injEq] at fst snd ⊢
    exact Prod.ext fst snd

theorem lookup_recorded {α : Type} (H : Oracle) (P : Program α) (addr : Transcript) {width : ℕ}
    (mem : (addr,width) ∈ (runLog (answer H) P).map (fun e => e.1)) :
    lookup (runLog (answer H) P) addr width = some (H addr width) := by
  let log := runLog (answer H) P
  obtain ⟨e,ins,eq⟩ := List.mem_map.mp mem
  have seen : (log.find? (fun e => e.1 == (addr,width))).isSome := List.find?_isSome.mpr ⟨e,ins,beq_iff_eq.mpr eq⟩
  obtain ⟨hit,found⟩ := Option.isSome_iff_exists.mp seen
  have good : (hit.1 == (addr,width)) = true := List.find?_some (p := fun e : (Σ q : Spec.Domain, Spec.Range q) => e.1 == (addr,width)) found
  have query := beq_iff_eq.mp good
  have reply := HistoryChallengeSchedule.logged_answer H P hit (List.mem_of_find?_eq_some found)
  simp only [lookup,show runLog (answer H) P = log from rfl,found,Option.map_some]
  rw [reply,query]

theorem recorded (H : Oracle) (A : Submitter a seed) (first : Submission a seed)
    (ok : checkAt a seed A H = some first) :
    let addr := HistoryReplayGammaLimit.address a seed first.1
    lookup (runLog (answer H) (checked a seed A)) addr = some (H addr 16) := by
  intro addr
  let log := runLog (answer H) (checked a seed A)
  have mem : (addr,16) ∈ log.map (fun e => e.1) := by
    rw [show log.map (fun e => e.1) = _ from verifier_reads a seed H A _ (((returned a seed H A _).mp ok).1)]
    exact List.mem_append_right _ (List.mem_of_getElem? (gamma_read a seed first.1))
  exact lookup_recorded H _ addr mem

def handler (addr : Transcript) (y : E) : QueryImpl Spec (OracleComp Spec) where
  toFun q := if q.1 = addr then pure ((encodeFq2 y).take q.2) else liftM (Spec.query q)

theorem simulate (addr : Transcript) (H : Oracle) (y : E) {α : Type} (rest : OracleComp Spec α) :
    evalWithAnswerFn (answer H) (simulateQ (handler addr y) rest) =
    evalWithAnswerFn (answer (CheckpointEntryRetry.replaceEntry addr H (fun z n => (encodeFq2 z).take n) y)) rest := by
  rw [evalWithAnswerFn_simulateQ]
  congr 1
  ext q
  by_cases hit : q.1 = addr <;> simp [handler,CheckpointEntryRetry.replaceEntry,answer,hit]

theorem simulate_log (addr : Transcript) (H : Oracle) (y : E) {α : Type} (rest : OracleComp Spec α) :
    let G := CheckpointEntryRetry.replaceEntry addr H (fun z n => (encodeFq2 z).take n) y
    runLog (answer H) (simulateQ (handler addr y) rest) =
      (runLog (answer G) rest).filter (fun e => e.1.1 != addr) := by
  intro G
  induction rest using OracleComp.inductionOn with
  | pure x => simp
  | query_bind q next ih =>
    simp only [simulateQ_bind,simulateQ_spec_query,runLog_bind]
    by_cases hit : q.1 = addr
    · simpa [handler,hit,G,CheckpointEntryRetry.replaceEntry,answer] using ih ((encodeFq2 y).take q.2)
    · simpa [handler,hit,G,CheckpointEntryRetry.replaceEntry,answer] using ih (H q.1 q.2)

abbrev Result := Option (E × Submission a seed) × ℕ

noncomputable def suffix (addr : Transcript) (rest : Submitter a seed) :
    (n : ℕ) → HistoryAdaptiveFork.ChosenFile.Retry.Tape E n → Program (Result a seed)
  | 0,_ => pure (none,0)
  | n+1,(y,ys) => do
    let row ← simulateQ (handler addr y) rest
    if let some r := row then
      if HistoryReplayGammaLimit.address a seed r.1 = addr then return (some (y,r),1)
    let (res,cost) ← suffix addr rest n ys
    return (res,cost+1)

variable (base : Oracle) (A : Submitter a seed) (t : Table a seed)

theorem suffix_eq (k : Key a seed) (n : ℕ) (ys : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    let H := CheckpointTableRetry.oracle _ base (entry a seed) t
    let rest := (checkpoint H k.val (checked a seed A)).2
    evalWithAnswerFn (answer H) (suffix a seed k.val rest n ys) = search a seed base A t k n ys := by
  intro H rest
  induction n with
  | zero => rfl
  | succ n ih =>
    rcases ys with ⟨y,ys⟩
    let G := CheckpointEntryRetry.replaceEntry k.val H (entry a seed k) y
    have eq : evalWithAnswerFn (answer H) (simulateQ (handler k.val y) rest) = outcome a seed base A t k y := by
      rw [simulate]
      exact (replay H k.val (checked a seed A) G (fun tr n ne => by simp [G,CheckpointEntryRetry.replaceEntry,ne])).1
    simp only [suffix,evalWithAnswerFn_bind,eq,search]
    cases outcome a seed base A t k y with
    | none => simp [ih]
    | some row =>
      by_cases same : HistoryReplayGammaLimit.address a seed row.1 = k.val <;> simp [same,ih]

noncomputable def run (A : Submitter a seed) (n : ℕ) (ys : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    Program (Option (Submission a seed × E × Submission a seed) × ℕ) := do
  let (some first,log) ← (checked a seed A).withQueryLog | return (none,0)
  let addr := HistoryReplayGammaLimit.address a seed first.1
  let some bytes := lookup log addr | return (none,0)
  let some rest := CheckpointCapture.resumeLog (fun tr => decide (tr = addr)) log (checked a seed A) | return (none,0)
  let (res,cost) ← suffix a seed addr rest n ys
  let z := sampleE Params.v1Modulus 2 bytes
  return (res.bind (fun p => if p.1 = z then none else some (first,p)),cost)

theorem run_eq (n : ℕ) (ys : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    let H := CheckpointTableRetry.oracle _ base (entry a seed) t
    evalWithAnswerFn (answer H) (run a seed A n ys) = branch a seed base A t n ys := by
  intro H
  simp only [run,evalWithAnswerFn_bind,evalWithAnswerFn_withQueryLog]
  rw [show evalWithAnswerFn (answer H) (checked a seed A) = original a seed base A t from rfl]
  cases ok : original a seed base A t with
  | none => simp [branch,ok]
  | some first =>
    have mem := covered a seed H A first ok
    let k : Key a seed := ⟨_,mem⟩
    have read := recorded a seed H A first ok
    simp only [branch,ok,dite_eq_left mem,read,CheckpointCapture.resumeLog_eq,evalWithAnswerFn_bind]
    have eq := suffix_eq a seed base A t k n ys
    change evalWithAnswerFn (answer H) (suffix a seed k.val (save H _ _).2 n ys) = _ at eq
    rw [eq]
    have dec : sampleE Params.v1Modulus 2 (H k.val 16) = t k := decoded a seed base t first.1 mem
    simp only [evalWithAnswerFn_pure]
    rw [show sampleE Params.v1Modulus 2 (H (HistoryReplayGammaLimit.address a seed first.1) 16) = t k from dec]

theorem deployed_run (n : ℕ) (ys : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    let H := (a.lane seed).xof.toFS.oracle
    evalWithAnswerFn (answer H) (run a seed A n ys) =
      branch a seed H A (deployedTable a seed) n ys := by
  simpa only [deployed] using run_eq a seed (a.lane seed).xof.toFS.oracle A (deployedTable a seed) n ys

end ProtogaLattice.Exec.IVC.CheckpointGammaRun
