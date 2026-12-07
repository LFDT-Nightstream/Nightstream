import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Match

/-! # Shared interpolated witnesses or a checked binding report from two capped pairs -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairAgreement
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf CheckpointReplayResidual
  CheckpointPhysicalReport CheckpointBlockMatch CheckpointReplayCompare CheckpointReplayMatch
  RoK RoK.SelectedCheckpoint

variable (a : Application) (seed : List UInt8) (p q : World) (v u : Reading a seed)

theorem shared (A : Producer a seed) (slack n L : ℕ) (left right : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run q = some u)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (statements : fileStatement a seed v.original.1 = fileStatement a seed u.original.1 ∨
      CheckpointTerminalRows.DigestCollision a seed v.original.1 u.original.1) :
    (fileStatement a seed v.original.1 = fileStatement a seed u.original.1 ∧ recovered a seed u = recovered a seed v) ∨
      ∃ b, report a seed v u = some b ∧ checkBytes a seed b = true := by
  cases rep : report a seed v u with
  | some b => exact Or.inr ⟨b,rfl,report_checked a seed v u b rep⟩
  | none =>
    left
    change ((digestReports a seed v u).find? (checkBytes a seed)).orElse _ = none at rep
    cases ds : (digestReports a seed v u).find? (checkBytes a seed) with
    | some b => simp [ds] at rep
    | none =>
      rw [ds,Option.orElse_none] at rep
      have noD := List.find?_eq_none.mp ds
      have noK : ∀ b ∈ [kernelBytes a seed v (first a seed u),kernelBytes a seed v (second a seed u)],
          checkBytes a seed b ≠ true := List.find?_eq_none.mp rep
      obtain ⟨_,keyP⟩ := (support a seed p A slack n left v (uncapped a seed A slack n L p left v hv)).2.2.2
      obtain ⟨_,keyQ⟩ := (support a seed q A slack n right u (uncapped a seed A slack n L q right u hu)).2.2.2
      rcases statements with st | coll
      case inr => exact (noD _ (by simp [digestReports]) (checked_digest a seed _ _ coll)).elim
      rcases pair_match a seed v (keyP cleanP) with m | win
      case inr => exact (noD _ (by simp [digestReports]) win).elim
      rcases pair_match a seed u (keyQ cleanQ) with k | win
      case inr => exact (noD _ (by simp [digestReports]) win).elim
      have run := congrArg (fun z => z.acc) st
      have cm : v.original.1.running.cm = u.original.1.running.cm := congrArg _ run
      have fr := congrArg (fun z => z.fresh) st
      rcases changing a seed v u A slack n L p q left right hv hu ⟨m,⟨cm,fr⟩,cm.trans k.1,fr.trans k.2⟩ with ws | one | two
      case inr.inl => exact (noK _ (List.mem_cons_self ..) one).elim
      case inr.inr => exact (noK _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)) two).elim
      exact ⟨st,ws⟩

end ProtogaLattice.Exec.IVC.CheckpointPairAgreement
