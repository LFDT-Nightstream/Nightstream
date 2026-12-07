import ProtogaLattice.Proofs.History.Checkpoint.Tree.TerminalRows
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Comparison
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.BlindRetry

/-! # Comparing candidates from the original final pair and an erased round retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointNestedPair

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork HistoryFoldCollision CheckpointPredecessor OracleComp
open CheckpointGamma (E)
open CheckpointFinalEntry (Words)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet

variable (a : Application) (seed : List UInt8)
abbrev Pair := Submission a seed × Words × Submission a seed
noncomputable def later (H : Oracle) (p : Pair a seed) :=
  CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed p.1.1) p.2.1
noncomputable def leaves (H : Oracle) (p : Pair a seed) :=
  (CheckpointLeaf.read a seed H p.1,CheckpointLeaf.read a seed (later a seed H p) p.2.2)
noncomputable def witnesses (H : Oracle) (p : Pair a seed) :=
  let z := leaves a seed H p
  candidate z.1 z.2

variable (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
noncomputable abbrev reports := CheckpointFinalFork.pairReports a seed id A n xs

theorem original_return (H : Oracle) (p : Pair a seed)
    (reported : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p) :
    evalWithAnswerFn (answer H) (HistoryJointOracle.checked a seed A) = some p.1 := by
  have hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some p := by
    simpa only [reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] using reported
  have valid := (CheckpointFinalFork.retained a seed id A H n xs p.1 p.2.2 p.2.1 hit).1
  have accepted := (validation a seed id A H p.1).1 valid
  exact (returned a seed H A p.1).2 ⟨accepted.1,(checked_row a seed H p.1).1 accepted.2⟩

theorem support (H : Oracle) (p : Pair a seed) (j : Fin 25)
    (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p) :
    let g := later a seed H p
    let z := leaves a seed H p
    evalWithAnswerFn (answer H) (check a seed p.1) = true ∧ evalWithAnswerFn (answer g) (check a seed p.2.2) = true ∧
      z.1.1 ≠ z.2.1 ∧ (CheckpointTerminalRows.DigestCollision a seed p.1.1 p.2.2.1 ∨
        CheckpointRound.addr a seed p.2.2.1 j = CheckpointRound.addr a seed p.1.1 j) := by
  intro g z
  have hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some p := by
    simpa only [reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] using got
  obtain ⟨hr,hs,key,ne⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs p.1 p.2.2 p.2.1 hit
  refine ⟨hr,hs,ne,?_⟩
  obtain ⟨idx,fresh,digest⟩ := HistoryCheckpointBytes.same_inputs a seed p.1.1 key.symm
    (CheckpointTreeRows.depth a seed H _ hr) (CheckpointTreeRows.depth a seed g _ hs)
  by_cases run : p.1.1.running = p.2.2.1.running
  · right
    have proof := HistoryCheckpointBytes.same_proof a seed p.1.1 p.2.2.1 key.symm
    have st : fileStatement a seed p.1.1 = fileStatement a seed p.2.2.1 := by simp only [fileStatement,idx,fresh,run,id_eq]
    simp only [CheckpointRound.addr,HistoryReplayGammaLimit.address,st,proof]
  · exact Or.inl ⟨run,digest⟩

variable (j : Fin 25) (m : ℕ) (ys : Retry.Tape E m)

noncomputable abbrev forkPairs :=
  fork a seed Prod.fst (reports a seed A n xs) j m ys

noncomputable def reference (Z : Oracle) (addr : Transcript) :=
  let out := CheckpointBlindRetry.attempts a seed Prod.fst (reports a seed A n xs) j Z addr m ys
  out.1.map fun p => (p.2.1.1,witnesses a seed (replace Z addr p.1) p.2)

def Break (H G : Oracle) (p r : Pair a seed) : Prop :=
  let z := leaves a seed H p
  let w := leaves a seed G r
  (∃ f g, f ∈ [p.1.1,p.2.2.1,r.1.1,r.2.2.1] ∧ g ∈ [p.1.1,p.2.2.1,r.1.1,r.2.2.1] ∧
    CheckpointTerminalRows.DigestCollision a seed f g) ∨
  CheckpointKernelCheck.kernel a seed (CheckpointKernelCheck.difference z.1 z.2 w.1) = true ∨
  CheckpointKernelCheck.kernel a seed (CheckpointKernelCheck.difference z.1 z.2 w.2) = true

theorem agreement_at_gamma (H G : Oracle) (p r : Pair a seed)
    (original : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p)
    (alternate : evalWithAnswerFn (answer G) (reports a seed A n xs) = some r)
    (key : HistoryReplayGammaLimit.address a seed r.1.1 = HistoryReplayGammaLimit.address a seed p.1.1) :
    Break a seed H G p r ∨ (fileStatement a seed p.1.1 = fileStatement a seed r.1.1 ∧ witnesses a seed G r = witnesses a seed H p) := by
  classical
  obtain ⟨p₁,p₂,dp,cp⟩ := support a seed A n xs H p 0 original
  obtain ⟨r₁,r₂,dr,cr⟩ := support a seed A n xs G r 0 alternate
  let files := [p.1.1,p.2.2.1,r.1.1,r.2.2.1]
  have coll f g (hf : f ∈ files) (hg : g ∈ files) (bad : CheckpointTerminalRows.DigestCollision a seed f g) :
      Break a seed H G p r := Or.inl ⟨f,g,hf,hg,bad⟩
  rcases cp with c | kp
  · exact Or.inl (coll _ _ (by simp [files]) (by simp [files]) c)
  rcases cr with c | kr
  · exact Or.inl (coll _ _ (by simp [files]) (by simp [files]) c)
  let O : Fin 4 → Oracle := ![H,later a seed H p,G,later a seed G r]
  let S : Fin 4 → Submission a seed := ![p.1,p.2.2,r.1,r.2.2]
  have ok (i : Fin 4) : evalWithAnswerFn (answer (O i)) (check a seed (S i)) = true := by
    fin_cases i
    · exact p₁
    · exact p₂
    · exact r₁
    · exact r₂
  have same (i : Fin 4) : HistoryReplayGammaLimit.address a seed (S i).1 = HistoryReplayGammaLimit.address a seed (S 0).1 := by
    fin_cases i
    · rfl
    · exact (CheckpointRound.compatible a seed _ _ 0 kp).1
    · exact key
    · exact (CheckpointRound.compatible a seed _ _ 0 kr).1.trans key
  obtain col | eq | br | br := CheckpointPairComparison.checked_at_gamma a seed O S ok same dp dr
  · obtain ⟨i,ne,dig⟩ := col
    exact Or.inl (coll _ _ (by simp [files,S]) (by fin_cases i <;> simp [S,files]) ⟨ne,dig⟩)
  · obtain ⟨idx,fresh,digest⟩ := CheckpointGammaFork.same_inputs a seed _ _ key
      (CheckpointTreeRows.depth a seed G _ r₁) (CheckpointTreeRows.depth a seed H _ p₁)
    by_cases run : r.1.1.running = p.1.1.running
    · right
      refine ⟨?_,eq⟩
      · simp only [fileStatement,idx,fresh,run]
    · exact Or.inl (coll _ _ (by simp [files]) (by simp [files]) ⟨run,digest⟩)
  · exact Or.inl (Or.inr (Or.inl br))
  · exact Or.inl (Or.inr (Or.inr br))

theorem agreement (H G : Oracle) (p r : Pair a seed)
    (original : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p)
    (alternate : evalWithAnswerFn (answer G) (reports a seed A n xs) = some r)
    (key : CheckpointRound.addr a seed r.1.1 j = CheckpointRound.addr a seed p.1.1 j) :
    Break a seed H G p r ∨ (fileStatement a seed p.1.1 = fileStatement a seed r.1.1 ∧ witnesses a seed G r = witnesses a seed H p) :=
  agreement_at_gamma a seed A n xs H G p r original alternate (CheckpointRound.compatible a seed _ _ j key).1

theorem recovered (H : Oracle) (p r : Pair a seed) (y : E)
    (hit : (evalWithAnswerFn (answer H) (forkPairs a seed A n xs j m ys)).1 = some (p,y,r)) :
    let addr := CheckpointRound.addr a seed p.1.1 j
    let G := replace H addr y
    let Z := replace H addr 0
    Break a seed H G p r ∨
      (fileStatement a seed p.1.1 = fileStatement a seed r.1.1 ∧ CheckpointRound.addr a seed r.1.1 j = addr ∧
       reference a seed A n xs j m ys Z addr = some (r.1.1,witnesses a seed H p)) := by
  classical
  intro addr G Z
  obtain ⟨orig,alt,key,_⟩ := CheckpointReportFork.retained a seed Prod.fst (reports a seed A n xs) j H m ys p r y hit
  have original := (validation a seed _ _ _ _).mp orig
  have alternate := (validation a seed _ _ _ _).mp alt
  rcases agreement a seed A n xs j H G p r original.1 alternate.1 key with br | ⟨st,eq⟩
  · exact Or.inl br
  right
  refine ⟨st,key,?_⟩
  have blind := (CheckpointBlindRetry.retained a seed Prod.fst (reports a seed A n xs) j H m ys p r y hit).1
  change (CheckpointBlindRetry.attempts a seed Prod.fst (reports a seed A n xs) j Z addr m ys).1 = _ at blind
  have cancel : replace Z addr y = G := by
    funext tr k
    by_cases h : tr = addr <;> simp [Z,G,replace,CheckpointEntryRetry.replaceEntry,h]
  simpa only [reference,blind,Option.map_some,cancel,Option.some.injEq,Prod.mk.injEq,true_and] using
    (show witnesses a seed G r = witnesses a seed H p from eq)
end ProtogaLattice.Exec.IVC.CheckpointNestedPair
