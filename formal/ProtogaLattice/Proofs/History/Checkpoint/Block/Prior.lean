import ProtogaLattice.Proofs.History.Checkpoint.Block.Leaf

/-! # Earlier verifier challenges on an accepting final-block retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockPrior
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology CheckpointBlockMatch
  CheckpointBlockLeaf CheckpointRoundCausal CheckpointSupport HistoryAddressResume HistoryAddressPrefixes
open OracleComp OracleSpec RoK.SelectedCheckpoint
local notation "Q" => Params.v1Modulus

theorem prefix_snoc {α : Type} {l u : List α} {op : α} (incl : l <+: u ++ [op]) (ne : l ≠ u ++ [op]) :
    l <+: u := by
  apply List.prefix_of_prefix_length_le incl (List.prefix_append _ _)
  have strict : l.length < (u ++ [op]).length :=
    lt_of_le_of_ne incl.length_le (fun eq => ne (incl.eq_of_length eq))
  simpa using strict

theorem earlier_reply (pp : F × F) (tr u : Transcript) (incl : tr <+: u) (p q : Equiv.Perm Block)
    (agree : ∀ e ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf pp) (u.map Duplex.opOf)).trace p,
      q e.1 = e.2) (n : ℕ) : Duplex.oracle ⟨q⟩ pp tr n = Duplex.oracle ⟨p⟩ pp tr n := by
  obtain ⟨tail,rfl⟩ := incl
  rw [List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace] at agree
  let C := RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf pp) (tr.map Duplex.opOf)
  have result := (replay_trace C p q (fun e he => agree e (List.mem_append_left _ he))).1
  simp only [Duplex.oracle,Duplex.run_eq]
  exact congrArg (fun out => (Duplex.bytesOfElems out.2).take n) result

variable (a : Application) (seed : List UInt8)
theorem scheduled_prefix (f : File a seed) (addr : Transcript) (n : ℕ)
    (mem : (addr,n) ∈ HistoryFileSchedule.reads a seed f) : addr <+: HistoryAdaptiveFork.checkpoint a seed f := by
  have h := List.mem_map_of_mem (f := Prod.fst) mem
  change addr ∈ (HistoryChallengeSchedule.chart (a.lane seed).xof (fileStatement a seed f) f.proof).map Prod.fst at h
  rw [chart_prefixes] at h
  rw [HistoryAdaptiveFork.checkpoint,CheckpointObserved.final_ops]
  exact prefix_mem h

theorem scheduled_equal (f : File a seed) (p q : Equiv.Perm Block) (addr : Transcript) (n : ℕ)
    (mem : (addr,n) ∈ HistoryFileSchedule.reads a seed f)
    (logged : ∀ e ∈ (absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p, q e.1 = e.2)
    (alpha : alphaWords (q (finalInput a seed f p)) = alphaWords (p (finalInput a seed f p))) :
    let H := leafOracle a seed p
    let G := leafOracle a seed q
    G addr n = CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed f)
      (finalWords (fileOutput a seed q f)) addr n := by
  intro H G
  let full := HistoryAdaptiveFork.checkpoint a seed f
  let u := CheckpointFileSchedule.absorbTranscript a seed f
  let endAlpha := alphaAddress a seed f
  have endOp : endAlpha = u ++ [squeeze "fold/alpha" kindC 1] := by
    rw [show endAlpha = alphaAddress a seed f from rfl,address]
    simp only [u,CheckpointFileSchedule.absorbTranscript,List.append_assoc,List.cons_append,List.nil_append]
  have endFull : full = endAlpha ++ [LaneFinalFork.request] := rfl
  have incl : addr <+: full := scheduled_prefix a seed f addr n mem
  by_cases isEnd : addr = full
  · subst addr
    simp only [CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,show HistoryAdaptiveFork.checkpoint a seed f = full from rfl,ite_true]
    exact (file_replies q a seed f).2 n
  simp only [CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,show HistoryAdaptiveFork.checkpoint a seed f = full from rfl,ite_eq_right isEnd]
  by_cases isAlpha : addr = endAlpha
  · subst addr
    have align := replay_input p (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F) q logged
    change Duplex.oracle ⟨q⟩ _ _ n = Duplex.oracle ⟨p⟩ _ _ n
    rw [(file_replies q a seed f).1 n,(file_replies p a seed f).1 n,align]
    exact congrArg (fun words : Words => (Duplex.bytesOfElems (List.ofFn words)).take n) alpha
  · have incl' := prefix_snoc (endFull ▸ incl) (endFull ▸ isEnd)
    have prior := prefix_snoc (endOp ▸ incl') (endOp ▸ isAlpha)
    exact earlier_reply (tag a seed) addr u prior p q logged n

theorem challenge_congr (f : File a seed) (G H : Oracle)
    (same : ∀ addr n, (addr,n) ∈ HistoryFileSchedule.reads a seed f → G addr n = H addr n) :
    ch a seed G f = ch a seed H f := by
  let X := (a.lane seed).xof
  let st := fileStatement a seed f
  let run := HistoryChallengeSchedule.run X st f.proof
  have val (O : Oracle) : evalWithAnswerFn (answer O) run = ch a seed O f := by
    have h := HistoryChallengeSchedule.run_eq (LaneReplyFork.withOracle X O) st f.proof
    rw [LaneReplyFork.withOracle_reads] at h
    exact h
  rw [← val G,← val H]
  apply evalWithAnswerFn_eq_of_forall_mem_runLog
  intro e he
  have mem : e.1 ∈ HistoryFileSchedule.reads a seed f := by
    change e.1 ∈ HistoryChallengeSchedule.chart X st f.proof
    rw [HistoryChallengeSchedule.chart,← HistoryChallengeSchedule.run_addresses X st f.proof G (fun _ _ => [])]
    exact List.mem_map.mpr ⟨e,he,rfl⟩
  exact same _ _ mem

theorem original_challenges (f : File a seed) (p q : Equiv.Perm Block)
    (logged : ∀ e ∈ (absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p, q e.1 = e.2)
    (alpha : alphaWords (q (finalInput a seed f p)) = alphaWords (p (finalInput a seed f p))) :
    let H := leafOracle a seed p
    let G := leafOracle a seed q
    ch a seed G f = {ch a seed H f with c := (ch a seed G f).c} := by
  intro H G
  have same := challenge_congr a seed f G _ (fun addr n mem => scheduled_equal a seed f p q addr n mem logged alpha)
  have newValue := (file_challenges q a seed f).2
  exact same.trans ((CheckpointTerminalRows.challenges a seed H f _).trans
    (congrArg (fun c => {ch a seed H f with c := c}) newValue.symm))

theorem matched_challenges (p q : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (clean : Clean a seed (guardedRun a seed A) p)
    (site : (inspect (finalInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed t.1)
    (running : r.1.running = t.1.running)
    (alpha : alphaWords (q (finalInput a seed r.1 p)) = alphaWords (p (finalInput a seed r.1 p))) :
    let H := leafOracle a seed p
    let G := leafOracle a seed q
    ch a seed G t.1 = {ch a seed H r.1 with c := (ch a seed G t.1).c} := by
  intro H G
  obtain ⟨got,ok⟩ := (verified_row a seed p A r).1 one
  have alt := ((verified_row a seed q A t).1 two).2
  obtain ⟨site',hs,_,_,logged,_,_⟩ := accepted_history a seed p A r got ok clean
  have eq : site' = s := Result.found.inj (hs.symm.trans site)
  subst site'
  have earlier := original_challenges a seed r.1 p q (fun e he => agree e (logged e he)) alpha
  obtain ⟨idx,fresh,_⟩ := same_inputs a seed r.1 key
    (CheckpointFileSchedule.accepted_index a seed r.1 ok) (CheckpointFileSchedule.accepted_index a seed t.1 alt)
  have proof := same_proof a seed r.1 t.1 key
  have st : fileStatement a seed r.1 = fileStatement a seed t.1 := by simp only [fileStatement,idx,fresh,running]
  have same : ch a seed G t.1 = ch a seed G r.1 := by simp only [ch,st,proof]
  rw [same]
  exact earlier

end ProtogaLattice.Exec.IVC.CheckpointBlockPrior
