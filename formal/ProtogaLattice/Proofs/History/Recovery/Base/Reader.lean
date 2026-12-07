import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow
import ProtogaLattice.Proofs.History.Recovery.Base.Opening

/-! # Validating a predecessor from the public base-fold witness before any retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseReader
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointPermutation
  CheckpointVerifierBudget CheckpointBlockLeaf CheckpointBlockChosen CheckpointReachedPair LaneCost
  OracleComp OracleSpec Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

def candidate (f : File a seed) (c : RqC Q 64) : Option (Opening (2^19)) :=
  let fresh := CheckpointBaseOpening.fromChallenge c f.witness
  if CheckpointPredecessor.checkOpening a seed f 0 fresh then some (.inl (0,fresh))
  else if f.folded.cm = 0 && CheckpointKernelCheck.kernel a seed f.witness then some (.inr f.witness) else none

theorem candidate_valid (f : File a seed) (c : RqC Q 64) (o : Opening (2^19))
    (hit : candidate a seed f c = some o) : f.Extracted (a.relation seed) o := by
  unfold candidate at hit
  dsimp only at hit
  split at hit
  next ok =>
    obtain rfl := Option.some.inj hit
    exact (CheckpointPredecessor.checkOpening_iff ..).mp ok
  next =>
    split at hit
    next ok =>
      obtain rfl := Option.some.inj hit
      simp only [Bool.and_eq_true] at ok
      exact (CheckpointKernelCheck.kernel_iff ..).mp ok.2
    next => cases hit

theorem zero_commitment_hit (f : File a seed) (c : RqC Q 64)
    (accept : f.Accepted (a.scheme seed) (a.relation seed))
    (zero : f.folded.cm = 0) (nonzero : f.witness ≠ 0) :
    ∃ o, candidate a seed f c = some o ∧ f.Extracted (a.relation seed) o := by
  let X := a.lane seed
  have run : laneDecide X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1))
      f.folded f.witness = true := accept.2
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,List.mem_finRange,
    forall_const] at run
  have kernel : CheckpointKernelCheck.kernel a seed f.witness = true := by
    simp only [CheckpointKernelCheck.kernel,Bool.and_eq_true,decide_eq_true_eq]
    exact ⟨⟨nonzero,fun j => (run.2 j).trans ((gamma_bound _).trans (by decide))⟩,run.1.1.trans zero⟩
  have existsHit : ∃ o, candidate a seed f c = some o := by
    unfold candidate
    dsimp only
    split
    · exact ⟨_,rfl⟩
    · simp [zero,kernel]
  obtain ⟨o,hit⟩ := existsHit
  exact ⟨o,hit,candidate_valid a seed f c o hit⟩

noncomputable def probe (f : File a seed) : OracleComp Mixed (Option (Opening (2^19))) :=
  if f.folds = 0 then
    (fun bytes => candidate a seed f (sampleChallenge Q 64 bytes)) <$>
      (liftM (Mixed.query (.inl (HistoryAdaptiveFork.checkpoint a seed f,40))) : OracleComp Mixed (List UInt8))
  else pure none

theorem probe_budget (f : File a seed) : MixedBound (probe a seed f) (rowCost a seed) := by
  unfold probe
  split
  · rw [mapBudget]
    apply (isQueryBound_query_iff ..).mpr
    exact (callBound_words _ _).trans (checkpoint_words a seed f)
  · exact isQueryBound_pure ..

variable (f : File a seed)

theorem mixed_read (H : CheckpointSupport.Oracle) (P : Block → Block) (tr : Transcript) (n : ℕ) :
    mixedAnswers H P (.inl (tr,n)) = H tr n := rfl

theorem probe_value (p : World) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (probe a seed f)) =
      if f.folds = 0 then candidate a seed f (sampleChallenge Q 64 (leafOracle a seed p (HistoryAdaptiveFork.checkpoint a seed f) 40)) else none := by
  rw [(mixed a seed p _).1]
  by_cases base : f.folds = 0
  · simp only [probe,ite_eq_left base,evalWithAnswerFn_map,evalWithAnswerFn_liftM_query]
    apply congrArg (candidate a seed f)
    apply congrArg (sampleChallenge Q 64)
    exact mixed_read (leafOracle a seed p) p _ _
  · simp only [probe,ite_eq_right base,evalWithAnswerFn_pure]

theorem deployed_value (base : f.folds = 0) :
    evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower a seed) (probe a seed f)) =
      candidate a seed f ((a.lane seed).foldChallenge f) := by
  rw [probe_value,ite_eq_left base,CheckpointDeployedWorld.oracle]
  rfl

theorem deployed_hit (base : f.folds = 0)
    (valid : f.Extracted (a.relation seed) (.inl (0,CheckpointBaseOpening.recover a seed f))) :
    evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower a seed) (probe a seed f)) =
      some (.inl (0,CheckpointBaseOpening.recover a seed f)) := by
  rw [deployed_value a seed f base]
  have ok := (CheckpointPredecessor.checkOpening_iff a seed f 0 _).2 valid
  change (if CheckpointPredecessor.checkOpening a seed f 0 (CheckpointBaseOpening.recover a seed f) then _ else _) = _
  rw [ite_eq_left ok]
  rfl

open CheckpointHistoryReplay CheckpointReachedPath AdaptiveChildStage in
noncomputable def advance (setup : KeyInput) (c : Limits) (stage : Stage setup) (L : ℕ) (bits : c.Tape) : Stage setup :=
  stage >>= fun record =>
    match (StageProjection.split record).2 with
    | none => pure record
    | some file => do
      let direct ← probe setup.app (List.ofFn setup.seed) file
      match direct with
      | some o => return advanceWith setup record (some (file,o))
      | none =>
        let pair ← embed (CheckpointPairFuel.cutoff L
          (CheckpointPairOpening.program setup.app (List.ofFn setup.seed) (submit setup stage) c.slack c.inner bits))
        return advanceWith setup record pair

open CheckpointHistoryReplay CheckpointReachedPath AdaptiveChildStage
variable (setup : KeyInput) (c : Limits) (stage : Stage setup)
local notation "pinned" => CheckpointDeployedWorld.world

theorem advances_directly (L : ℕ) (bits : c.Tape) (file : File setup.app (List.ofFn setup.seed)) (o : Opening (2^19))
    (pending : (StageProjection.split (stateAt setup stage pinned).2).2 = some file)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app (List.ofFn setup.seed))
      (probe setup.app (List.ofFn setup.seed) file)) = some o) :
    stateAt setup (CheckpointBaseReader.advance setup c stage L bits) pinned =
      AdaptiveChildStage.advance (stateAt setup stage pinned,o) := by
  let M := mixedAnswers (leafOracle setup.app (List.ofFn setup.seed) pinned) pinned
  apply congrArg (Sigma.mk setup)
  have state := (mixed setup.app (List.ofFn setup.seed) pinned stage).1
  change (StageProjection.split (evalWithAnswerFn (answers pinned) (simulateQ _ stage))).2 = some file at pending
  rw [state] at pending
  rw [(mixed setup.app (List.ofFn setup.seed) pinned _).1] at hit ⊢
  rw [CheckpointBaseReader.advance,evalWithAnswerFn_bind]
  simp only [pending,evalWithAnswerFn_bind,hit,evalWithAnswerFn_pure]
  change advanceWith setup (evalWithAnswerFn M stage) (some (file,o)) = _
  rw [← show evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app (List.ofFn setup.seed)) stage) =
      evalWithAnswerFn M stage from state]
  rfl

theorem advance_budget (S L : ℕ) (bits : c.Tape) (bound : MixedBound stage S) :
    MixedBound (CheckpointBaseReader.advance setup c stage L bits) (S+(rowCost setup.app (List.ofFn setup.seed)+L)) := by
  unfold CheckpointBaseReader.advance
  apply appendBudget bound
  intro record
  split
  next => exact isQueryBound_pure ..
  next file _ =>
    apply appendBudget (probe_budget setup.app (List.ofFn setup.seed) file)
    intro result
    cases result with
    | some o => exact isQueryBound_pure ..
    | none =>
      dsimp only
      rw [bind_pure_comp,mapBudget]
      exact CheckpointPairFuel.embed_bound (CheckpointPairFuel.cutoff_bound ..)

open HistoryChainSoundness InitialHistoryRecord
local notation "r" => stateAt setup stage pinned

theorem reached (L : ℕ) (bits : c.Tape) (file : File setup.app (List.ofFn setup.seed)) (o : Opening (2^19))
    (inv : Invariant 1 r) (row : (StageProjection.split r.2).2 = some file) (base : file.folds = 0)
    (hit : candidate setup.app (List.ofFn setup.seed) file (setup.lane.foldChallenge file) = some o) :
    let last := stateAt setup (CheckpointBaseReader.advance setup c stage L bits) pinned
    ∃ result, last.2.2 = .done result ∧ result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) r.2.1 := by
  intro last
  have step := advances_directly setup c stage L bits file o row ((deployed_value _ _ file base).trans hit)
  have opens : Opens r o := by
    by_contra fail
    obtain ⟨f,pending,_,bad⟩ := HistoryOpeningChain.miss_of_invariant inv o fail
    cases Option.some.inj (pending.symm.trans row)
    exact bad (candidate_valid _ _ _ _ _ hit)
  have next := (HistoryChainSoundness.next inv opens).2
  have same := eq_of_heq (Sigma.mk.inj step).2
  have pend := congrArg (fun x : State setup => x.2) same
  have good : last.2.2.Good setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) 0 r.2.1 := pend.symm ▸ next
  cases h : last.2.2 with
  | done e =>
    rw [h] at good
    exact ⟨e,rfl,good⟩
  | fold i _ _ _ _ =>
    rw [h] at good
    exact False.elim (Nat.not_succ_le_zero 0 (good.1.trans good.2.1))
theorem accepted (A : CheckpointClearHistory.Producer setup) (L : ℕ) (bits : c.Tape)
    (f : File setup.app (List.ofFn setup.seed)) (o : Opening (2^19)) :
    let original := CheckpointClearHistory.original setup A pinned
    let first := CheckpointClearHistory.start setup A
    let record := stateAt setup first pinned
    original.steps ≤ 1 → clearAccepts setup.app (List.ofFn setup.seed) original →
    (StageProjection.split record.2).2 = some f → f.folds = 0 →
    candidate setup.app (List.ofFn setup.seed) f (setup.lane.foldChallenge f) = some o →
    ∃ result, (stateAt setup (CheckpointBaseReader.advance setup c first L bits) pinned).2.2 = .done result ∧
      result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) original := by
  intro original first record one ok row base hit
  have start := CheckpointClearHistory.start_value setup A pinned
  have inv := HistoryChainSoundness.initial ⟨setup,original⟩ one ok
  change Invariant 1 (InitialHistoryRecord.record ⟨setup,CheckpointClearHistory.original setup A pinned⟩) at inv
  rw [← start] at inv
  have same := congrArg (fun s : State setup => s.1) (eq_of_heq (Sigma.mk.inj start).2)
  change record.2.1 = original at same
  obtain ⟨result,done,valid⟩ := reached setup c first L bits f o inv row base hit
  exact ⟨result,done,same ▸ valid⟩

end ProtogaLattice.Exec.IVC.CheckpointBaseReader
