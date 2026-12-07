import ProtogaLattice.Proofs.History.Submission.CausalFile
import ProtogaLattice.Proofs.History.Checkpoint.Replay.DeployedReply

/-! # Running one byte-query prover in the original submission and witness replays -/

namespace ProtogaLattice.Exec.IVC.HistoryByteSubmission

open OracleSpec OracleComp AdaptiveFoldGame HistoryCheckpointGame HistoryFoldFork
  HistoryAdaptiveFork.ChosenFile HistoryCausalFile HistoryAddressResume InteractiveGame

variable (a : Application) (seed : List UInt8)

abbrev Program (α : Type) := OracleComp HistoryAddressResume.Spec α

noncomputable def blockReader : QueryImpl HistoryAddressResume.Spec (OracleComp Source) :=
  ⟨fun (tr,n) => if tr.getLast? = some LaneFinalFork.request then
    (fun words : Words => (Duplex.bytesOfElems (List.ofFn words)).take n) <$> liftM (Source.query (.inr tr))
    else pure ((a.lane seed).xof.toFS.oracle tr n)⟩

noncomputable def deployedWords (tr : Transcript) : Words :=
  fun i => (tr.foldl (Duplex.step Duplex.v1) (a.lane seed).xof.start).2.getD i.val 0

noncomputable def deployedSource : QueryImpl Source Id where
  toFun
    | .inl n => (0 : Fin (n+1))
    | .inr tr => deployedWords a seed tr

theorem last_words (initial : Duplex.State Params.v1Modulus × List (Fin Params.v1Modulus))
    (tr : Transcript) (last : tr.getLast? = some LaneFinalFork.request) :
    let words := (tr.foldl (Duplex.step Duplex.v1) initial).2
    List.ofFn (fun i : Fin 5 => words.getD i.val 0) = words := by
  obtain ⟨before,rfl⟩ := List.getLast?_eq_some_iff.mp last
  let st := before.foldl (Duplex.step Duplex.v1) initial
  have width : (Duplex.step Duplex.v1 st LaneFinalFork.request).2.length = 5 := by
    rw [show LaneFinalFork.request = ⟨.squeeze,labelBytes "fold/c",kindC :: wordBytes 4 1⟩ from rfl,
      Circuit.step_squeeze,Circuit.length_squeezeVs,Circuit.requested_eq _ (by decide)]
    rfl
  simp only [List.foldl_append,List.foldl_cons,List.foldl_nil]
  change List.ofFn (fun i : Fin 5 => (Duplex.step Duplex.v1 st LaneFinalFork.request).2.getD i.val 0) = _
  apply List.ext_getElem
  · simpa only [List.length_ofFn] using width.symm
  · intro i hi hj
    rw [List.getElem_ofFn,List.getD_eq_getElem _ _ hj]

theorem deployed_read (q : HistoryAddressResume.Spec.Domain) :
    evalWithAnswerFn (deployedSource a seed) (blockReader a seed q) = answer (a.lane seed).xof.toFS.oracle q := by
  rcases q with ⟨tr,n⟩
  change evalWithAnswerFn _ (if _ then _ else _) = (a.lane seed).xof.toFS.oracle tr n
  split
  · rename_i last
    simp only [evalWithAnswerFn_map,evalWithAnswerFn_liftM_query]
    exact congrArg (fun words => (Duplex.bytesOfElems words).take n) (last_words (a.lane seed).xof.start tr last)
  · rfl

theorem deployed_run {α : Type} (A : Program α) :
    evalWithAnswerFn (deployedSource a seed) (simulateQ (blockReader a seed) A) =
      evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle) A := by
  rw [evalWithAnswerFn_simulateQ]
  exact congrArg (fun impl => evalWithAnswerFn impl A) (QueryImpl.ext (deployed_read a seed))

abbrev Submitter := Program (Option (Submission a seed))

noncomputable def witnessProgram (A : Submitter a seed) : WitnessProgram a seed :=
  (fun result => (result.map Prod.snd).getD (fun _ => 0)) <$> A

theorem submitted_check (A : Submitter a seed) (f : File a seed) (y : ↥paths) :
    let result := evalWithAnswerFn (answer (HistoryPathFeed.pathHash a seed f y.val).toFS.oracle) A
    byteAccepts a seed f (witnessProgram a seed A) y = true ↔
      HistoryPathFeed.verifierAt a seed f y.val ((result.map Prod.snd).getD (fun _ => 0)) := by
  classical
  simp only [byteAccepts,witnessProgram,evalWithAnswerFn_map,decide_eq_true_eq]

open scoped ENNReal
attribute [local instance] HistoryAdaptiveFork.ChosenFile.measure
set_option maxRecDepth 5000
attribute [local irreducible] paths

theorem stage (A : Submitter a seed) (k slack n m : ℕ) (τ : ℝ≥0∞) :
    let submit := simulateQ (blockReader a seed) A
    let witnesses := fun _ : File a seed => witnessProgram a seed A
    let plan := replayPlan a seed witnesses
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanByteLoss a seed witnesses k submit slack n :=
  HistoryCausalFile.stage a seed _ k _ slack n m τ

end ProtogaLattice.Exec.IVC.HistoryByteSubmission
