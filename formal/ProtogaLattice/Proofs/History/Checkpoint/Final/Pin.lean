import ProtogaLattice.Proofs.History.Checkpoint.Recovery.OneFold

/-! # A public final-reply check that preserves the original run and prevents a distinct accepting replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointFinalPin
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointReportFork OracleSpec OracleComp
open HistoryAdaptiveFork.ChosenFile (Submission)
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open CheckpointFinalEntry (Words)
variable (a : Application) (seed : List UInt8) (base : Oracle) (A : Submitter a seed)

noncomputable def guarded : Submitter a seed := do
  let some row ← A | return none
  let k := HistoryAdaptiveFork.checkpoint a seed row.1
  let bytes ← liftM (Spec.query (k,40))
  return if bytes = base k 40 then some row else none

theorem returned (H : Oracle) (r : Submission a seed) :
    evalWithAnswerFn (answer H) (guarded a seed base A) = some r ↔
      evalWithAnswerFn (answer H) A = some r ∧
        H (HistoryAdaptiveFork.checkpoint a seed r.1) 40 = base (HistoryAdaptiveFork.checkpoint a seed r.1) 40 := by
  simp only [guarded,evalWithAnswerFn_bind]
  cases result : evalWithAnswerFn (answer H) A with
  | none => simp
  | some row =>
    simp only [evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query,evalWithAnswerFn_pure,Option.some.injEq]
    change (if H _ 40 = base _ 40 then some row else none) = some r ↔ _
    split <;> grind

theorem original :
    evalWithAnswerFn (answer base) (guarded a seed base A) = evalWithAnswerFn (answer base) A := by
  simp only [guarded,evalWithAnswerFn_bind]
  cases evalWithAnswerFn (answer base) A <;> simp [answer]

theorem reads (H : Oracle) :
    runLog (answer H) (guarded a seed base A) =
      runLog (answer H) A ++ ((evalWithAnswerFn (answer H) A).toList.map fun r =>
        let k := HistoryAdaptiveFork.checkpoint a seed r.1
        (⟨(k,40),H k 40⟩ : (q : Spec.Domain) × Spec.Range q)) := by
  simp only [guarded,runLog_bind]
  cases evalWithAnswerFn (answer H) A <;> simp [answer]

theorem no_pair (n : ℕ) (xs : Tape Words n) :
    (evalWithAnswerFn (answer base) (CheckpointFinalFork.fork a seed id (guarded a seed base A) n xs)).1 = none := by
  apply Option.eq_none_iff_forall_not_mem.mpr
  rintro ⟨r,x,s⟩ got
  let k := HistoryAdaptiveFork.checkpoint a seed r.1
  let G := CheckpointFinalFork.replace base k x
  obtain ⟨_,alt,key,diff⟩ := CheckpointFinalFork.retained a seed id (guarded a seed base A) base n xs r s x got
  have raw := ((returned a seed base A G s).1 ((validation a seed id _ G s).1 alt).1).2
  change HistoryAdaptiveFork.checkpoint a seed s.1 = k at key
  rw [key] at raw
  have value : G k 40 = Duplex.bytesOfElems (List.ofFn x) := by
    simp [G,CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,CheckpointFinalFork.bytes,Circuit.length_bytesOfElems]
  exact diff ((sampleChallenge_elems (by decide) x).symm.trans (congrArg (sampleChallenge Params.v1Modulus 64) (value.symm.trans raw)))

theorem checked_original :
    evalWithAnswerFn (answer base) (validate a seed id (guarded a seed base A)) =
      evalWithAnswerFn (answer base) (validate a seed id A) := by
  simp only [validate,evalWithAnswerFn_bind,original]

theorem recovery (b : HistoryRawPath.Blocks) (n : ℕ) (xs : Tape Words n) :
    CheckpointOneFold.accepted a seed (guarded a seed base A) base = CheckpointOneFold.accepted a seed A base ∧
    CheckpointOneFold.recovered a seed (guarded a seed base A) b n xs base = 0 := by
  constructor
  · simp only [CheckpointOneFold.accepted,checked_original]
  · have no := no_pair a seed base A n xs
    unfold CheckpointOneFold.recovered
    simp only [CheckpointPredecessor.extract,evalWithAnswerFn_bind,no,evalWithAnswerFn_pure]
    cases evalWithAnswerFn (answer base) (validate a seed id (guarded a seed base A)) <;> simp [CheckpointPredecessor.credit]


theorem deployed (b : HistoryRawPath.Blocks) (n : ℕ) (xs : Tape Words n) :
    let H := (a.lane seed).xof.toFS.oracle
    let pinned := guarded a seed H A
    runLog (answer H) pinned = runLog (answer H) A ++ ((evalWithAnswerFn (answer H) A).toList.map fun r =>
      let k := HistoryAdaptiveFork.checkpoint a seed r.1
      (⟨(k,40),H k 40⟩ : (q : Spec.Domain) × Spec.Range q)) ∧
    evalWithAnswerFn (answer H) (validate a seed id pinned) = evalWithAnswerFn (answer H) (validate a seed id A) ∧
      (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id pinned n xs)).1 = none ∧
      CheckpointOneFold.recovered a seed pinned b n xs H = 0 :=
  ⟨reads a seed _ A _,checked_original a seed _ A,no_pair a seed _ A n xs,(recovery a seed _ A b n xs).2⟩

end ProtogaLattice.Exec.IVC.CheckpointFinalPin
