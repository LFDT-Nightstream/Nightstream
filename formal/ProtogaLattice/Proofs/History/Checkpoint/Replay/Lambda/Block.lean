import ProtogaLattice.Proofs.History.Checkpoint.Address.AbsorbedSite
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Block

/-! # First exposure and matched prior data for the physical stacking challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaBlock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes
  CheckpointFinalBlock CheckpointPermutation CheckpointBlockChronology CheckpointBlockExposure
  CheckpointBlockMatch CheckpointRoundCausal CheckpointBlockLeaf OracleSpec OracleComp RoK.SelectedCheckpoint
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

noncomputable def absorbedOps (f : File a seed) :=
  CheckpointRound.addr a seed f 24 ++ [absorb "sum/values" f.proof.valueBytes]

noncomputable def tail (f : File a seed) :=
  [squeeze "sum/lambda" kindE 3,absorb "sum/claims" f.proof.claimBytes] ++
    CheckpointSigmaBlock.afterClaims (RqC.encodeVec f.proof.F)

theorem at_address (f : File a seed) :
    CheckpointValueAddress.addr a seed f = absorbedOps a seed f ++ [squeeze "sum/lambda" kindE 3] := by
  simp [absorbedOps,CheckpointValueAddress.addr,CheckpointValueAddress.appendValues,StackProof.valueBytes,List.append_assoc]

theorem file_ops (f : File a seed) :
    HistoryAdaptiveFork.checkpoint a seed f = absorbedOps a seed f ++ tail a seed f := by
  rw [CheckpointSigmaBlock.file_ops,CheckpointSigmaBlock.absorbedOps,at_address]
  simp [tail,List.append_assoc]

noncomputable abbrev program := CheckpointAbsorbedSite.program a seed (absorbedOps a seed)
noncomputable abbrev rawInput := CheckpointAbsorbedSite.inputAt a seed (absorbedOps a seed)

theorem full (f : File a seed) (p : Equiv.Perm Block) : ((program a seed f).run p).1.squeezePos = Fin.last 12 := by
  change ((RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((absorbedOps a seed f).map Duplex.opOf)).run p).1.squeezePos = Fin.last 12
  rw [← Duplex.run_eq]
  simp [absorbedOps,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
  rfl

theorem query (f : File a seed) (p : Equiv.Perm Block) (n : ℕ) :
    (rawInput a seed f p,p (rawInput a seed f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  change _ ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((HistoryAdaptiveFork.checkpoint a seed f).map Duplex.opOf)).trace p
  rw [file_ops,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  apply List.mem_append_right
  have first : Duplex.opOf (q := Q) (squeeze "sum/lambda" kindE 3) = .squeeze 6 := by
    change RoK.SpongeOp.squeeze (Duplex.requested (kindE :: wordBytes 4 3)) = _
    rfl
  simp only [tail,List.cons_append,List.nil_append,List.map_cons,first,List.foldlM_cons,
    RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  simp only [RoK.Duplex.step,RoK.OracleComp.trace_map,RoK.Duplex.squeeze,
    RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  change (rawInput a seed f p,p (rawInput a seed f p)) ∈ (RoK.Duplex.squeezeOne ((program a seed f).run p).1).trace p
  simp only [RoK.Duplex.squeezeOne,full,ite_true,RoK.OracleComp.trace_map,RoK.OracleComp.trace_ask,List.mem_singleton]
  rfl

def lambdaWords (b : Block) : Fin 6 → Fin Q :=
  fun i => b.1 ⟨i.val,by change _ < 12; omega⟩

theorem squeezeSix (st : Duplex.State Q) (h : st.squeezePos = Fin.last 12) :
    RoK.Duplex.squeeze st 6 = RoK.OracleComp.query st.block
      (fun b => pure (List.ofFn (lambdaWords b),atPos b 6)) := by
  have first : RoK.Duplex.squeezeOne st =
      (fun b : Block => (b.1 0,atPos b 1)) <$> RoK.OracleComp.ask st.block := by
    simp only [RoK.Duplex.squeezeOne,h,ite_true]
    rfl
  rw [RoK.Duplex.squeeze,first]
  apply congrArg (RoK.OracleComp.query st.block)
  funext b
  change ((fun p => (b.1 0 :: p.1,p.2)) <$> RoK.Duplex.squeeze (atPos b 1) 5) = _
  rw [slice b 1 5 (by decide),mapPure]
  rfl

theorem file_challenge (f : File a seed) (p : Equiv.Perm Block) :
    (ch a seed (leafOracle a seed p) f).lam =
      CheckpointLambdaUniform.triples (p (rawInput a seed f p)) := by
  rw [CheckpointValueAddress.challenge]
  change sampleEs Q 2 3 (Duplex.oracle ⟨p⟩ (tag a seed) (CheckpointValueAddress.addr a seed f) 48) = _
  rw [at_address,Duplex.oracle]
  have step : Duplex.run ⟨p⟩ (tag a seed) (absorbedOps a seed f ++ [squeeze "sum/lambda" kindE 3]) =
      Duplex.step ⟨p⟩ (Duplex.run ⟨p⟩ (tag a seed) (absorbedOps a seed f)) (squeeze "sum/lambda" kindE 3) := by
    simp only [Duplex.run,List.foldl_append,List.foldl_cons,List.foldl_nil]
  rw [step,Duplex.step,Duplex.run_eq]
  have first : Duplex.opOf (q := Q) (squeeze "sum/lambda" kindE 3) = .squeeze 6 := rfl
  simp only [first,RoK.Duplex.step,RoK.OracleComp.run_map]
  change sampleEs Q 2 3 ((Duplex.bytesOfElems
    ((RoK.Duplex.squeeze ((program a seed f).run p).1 6).run p).1).take 48) = _
  rw [squeezeSix _ (full a seed f p)]
  change sampleEs Q 2 3 ((Duplex.bytesOfElems (List.ofFn (lambdaWords (p (rawInput a seed f p))))).take 48) = _
  refine (Circuit.sampleEs_pairE (r := 2) (by decide) 3 _ (by simp)).trans ?_
  funext i
  fin_cases i <;> rfl


theorem round_in_values (f : File a seed) (i : Fin 25) : CheckpointRound.addr a seed f i <+: absorbedOps a seed f := by
  have all : f.proof.roundBytes.take ((24 : Fin 25).val+1) = f.proof.roundBytes :=
    List.take_of_length_le (by simp [StackProof.roundBytes])
  have take : f.proof.roundBytes.take (i.val+1) <+: f.proof.roundBytes := List.take_prefix ..
  have ext := (take.map roundOps).flatten
  have inc : CheckpointRound.addr a seed f i <+: CheckpointRound.addr a seed f 24 := by
    obtain ⟨tail,ht⟩ := ext
    exact ⟨tail,by simp only [CheckpointRound.addr,CheckpointRound.extend,all,List.append_assoc,ht]⟩
  exact inc.trans (List.prefix_append _ _)

theorem beta_in_values (f : File a seed) : CheckpointInitialFork.addr a seed .beta f <+: absorbedOps a seed f := by
  have h : CheckpointInitialFork.addr a seed .beta f <+: HistoryReplayGammaLimit.address a seed f := by
    rw [← CheckpointInitialFork.gamma]
    exact ⟨[CheckpointInitialFork.Point.gamma.request],by simp only [CheckpointInitialFork.addr,CheckpointInitialFork.Point.ops,List.append_assoc]; rfl⟩
  exact (h.trans (List.prefix_append _ _)).trans (round_in_values a seed f 24)

theorem fields_of_prefix (f g : File a seed) (p q : Equiv.Perm Block)
    (key : CheckpointValueAddress.addr a seed f = CheckpointValueAddress.addr a seed g)
    (logged : ∀ e ∈ (program a seed f).trace p, q e.1 = e.2) :
    let c := ch a seed (leafOracle a seed p) f
    let d := ch a seed (leafOracle a seed q) g
    c.βlo = d.βlo ∧ c.ρ = d.ρ := by
  intro c d
  let H := leafOracle a seed p
  let G := leafOracle a seed q
  have earlier (tr : Transcript) (n : ℕ) (incl : tr <+: absorbedOps a seed f) : H tr n = G tr n :=
    (CheckpointBlockPrior.earlier_reply (tag a seed) tr (absorbedOps a seed f) incl p q logged n).symm
  obtain ⟨roundKey,_,_⟩ := CheckpointValueAddress.compatible a seed f g key
  obtain ⟨gamma,ms⟩ := CheckpointRound.compatible a seed f g 24 roundKey
  have full (z : File a seed) : z.proof.roundBytes.take ((24 : Fin 25).val+1) = z.proof.roundBytes :=
    List.take_of_length_le (by simp [StackProof.roundBytes])
  rw [full,full] at ms
  have shared (i : Fin 25) : CheckpointRound.addr a seed f i = CheckpointRound.addr a seed g i := by
    simp only [CheckpointRound.addr,gamma,ms]
  have beta : CheckpointInitialFork.addr a seed .beta f = CheckpointInitialFork.addr a seed .beta g := by
    rw [← CheckpointInitialFork.gamma,← CheckpointInitialFork.gamma] at gamma
    simpa only [CheckpointInitialFork.addr,List.append_left_inj] using gamma
  refine ⟨?_,?_⟩
  · change CheckpointInitialFork.draw a seed .beta H f = CheckpointInitialFork.draw a seed .beta G g
    rw [CheckpointInitialFork.challenge,CheckpointInitialFork.challenge,← beta,earlier _ _ (beta_in_values a seed f)]
  · funext i
    change (laneChallenges _ _ _).ρ i = (laneChallenges _ _ _).ρ i
    rw [CheckpointRound.verifier_challenge,CheckpointRound.verifier_challenge,← shared i]
    exact congrArg _ (earlier _ 16 (round_in_values a seed f i))

noncomputable abbrev accepted_history :=
  CheckpointAbsorbedSite.accepted_history a seed (absorbedOps a seed) (tail a seed) (file_ops a seed) (query a seed)

theorem returned_matching (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) A) = some t)
    (cleanP : Clean a seed (simulateQ (lower a seed) (guard a seed A)) p) (cleanQ : Clean a seed (simulateQ (lower a seed) (guard a seed A)) q)
    (hf : r.1.folds < 64) (hg : t.1.folds < 64)
    (site : (inspect (rawInput a seed r.1 p) (forward (simulateQ (lower a seed) (guard a seed A))) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    let c := ch a seed (leafOracle a seed p) r.1
    let d := ch a seed (leafOracle a seed q) t.1
    absorbedOps a seed r.1 = absorbedOps a seed t.1 ∧
      r.1.proof.v1 = t.1.proof.v1 ∧ r.1.proof.v0 = t.1.proof.v0 ∧
      c.βlo = d.βlo ∧ c.ρ = d.ρ ∧
      (fileStatement a seed r.1 = fileStatement a seed t.1 ∨
        CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  intro c d
  have blocks := CheckpointAbsorbedSite.returned_blocks a seed (absorbedOps a seed) (tail a seed) (file_ops a seed)
    (query a seed) A p q r t s one two cleanP cleanQ site agree same
  have ops := CheckpointAbsorbedSite.matching_ops a seed (absorbedOps a seed) r.1 (tail a seed)
    (file_ops a seed) t.1 (fun _ _ => rfl) hf hg blocks
  have key : CheckpointValueAddress.addr a seed r.1 = CheckpointValueAddress.addr a seed t.1 := by
    rw [at_address,at_address,ops]
  obtain ⟨rounds,v1,v0⟩ := CheckpointValueAddress.compatible a seed r.1 t.1 key
  have gamma := (CheckpointRound.compatible a seed r.1 t.1 24 rounds).1
  obtain ⟨idx,fresh,digest⟩ := CheckpointGammaFork.same_inputs a seed r.1 t.1 gamma hf hg
  obtain ⟨s',loc,_,_,prior,_,_⟩ := CheckpointAbsorbedSite.returned_history a seed (absorbedOps a seed) (tail a seed)
    (file_ops a seed) (query a seed) p A r one cleanP
  have eq : s' = s := Result.found.inj (loc.symm.trans site)
  subst s'
  obtain ⟨beta,rho⟩ := fields_of_prefix a seed r.1 t.1 p q key (fun e he => agree e (prior e he))
  refine ⟨ops,v1,v0,beta,rho,?_⟩
  by_cases run : r.1.running = t.1.running
  · exact Or.inl (by simp only [fileStatement,idx,fresh,run])
  · exact Or.inr ⟨run,digest⟩

theorem matching (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (rawInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    let c := ch a seed (leafOracle a seed p) r.1
    let d := ch a seed (leafOracle a seed q) t.1
    absorbedOps a seed r.1 = absorbedOps a seed t.1 ∧
      r.1.proof.v1 = t.1.proof.v1 ∧ r.1.proof.v0 = t.1.proof.v0 ∧
      c.βlo = d.βlo ∧ c.ρ = d.ρ ∧
      (fileStatement a seed r.1 = fileStatement a seed t.1 ∨
        CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  intro c d
  obtain ⟨_,ok⟩ := (verified_row a seed p A r).mp one
  obtain ⟨_,ok'⟩ := (verified_row a seed q A t).mp two
  let hf := CheckpointFileSchedule.accepted_index a seed r.1 ok
  let hg := CheckpointFileSchedule.accepted_index a seed t.1 ok'
  exact returned_matching a seed (verified a seed A) p q r t s one two cleanP cleanQ hf hg site agree same

end ProtogaLattice.Exec.IVC.CheckpointLambdaBlock
