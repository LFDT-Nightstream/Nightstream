import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Verifier

/-! # The physical stacking query and its fixed reading projection in the original submitted fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalInitial
open LaneCost Protocols.IVC AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointSetupProjection
  CheckpointRoundOrder CheckpointInitialBlock CheckpointBlockExposure CheckpointInitialUniform
  CheckpointTargetCheck Finset
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Modulus" => Params.v1Modulus

noncomputable def statement (k : KeyInput) (f : FoldClaim k.lane.types) (pp : FramedStateHash.Words) (acc : List (Fin Modulus)) : Transcript :=
  let st := {fileStatement k.app (List.ofFn k.seed) f with
    pp := Duplex.bytesOfElems (List.ofFn pp)}
  laneStatementTranscript (fun _ => Duplex.bytesOfElems acc) st

noncomputable def statementOps (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  statement k f ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p)

open Math Protocols CheckpointGamma in
noncomputable def candidateReadings (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (u : NegaQ Params.v1Modulus 64) (w : CheckpointTrueRound.Witness) :=
  let X := k.lane
  let ch := verifierChallenges k g p
  laneReads (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) X.dk.cs.toSpec X.dk.cs.pubSet
    (toRqLin (laneToLinC X.idx X.bits g.running)) ch.βlo ch.ρ u w

end ProtogaLattice.Exec.IVC.CheckpointOriginalInitial

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalStack
open LaneCost Protocols.IVC AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointSetupProjection
  CheckpointRoundOrder CheckpointInitialBlock CheckpointBlockExposure CheckpointInitialUniform
  CheckpointTargetCheck Finset
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Modulus" => Params.v1Modulus

open CheckpointOriginalInitial Kind14History CheckpointOriginalSite CheckpointFinalBlock CheckpointInitialWalk
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords digest fileStatement RoK.Duplex.squeeze RoK.OracleComp.run

open HistoryAddressPrefixes in
noncomputable def stackingPrefix (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  statementOps k g p ++ roundSuffix k g ++ [absorb "sum/values" g.proof.valueBytes]

noncomputable def stackingState (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  (Duplex.run ⟨p⟩ (tag k.app (List.ofFn k.seed)) (stackingPrefix k g p)).1

open HistoryAddressPrefixes in
theorem stacking_reply (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (verifierChallenges k g p).lam = CheckpointLambdaUniform.triples (p (stackingState k g p).block) := by
  let pre := stackingPrefix k g p
  let st := stackingState k g p
  let tag' := tag k.app (List.ofFn k.seed)
  let op := squeeze "sum/lambda" kindE 3
  have address : (verifierChallenges k g p).lam = sampleEs Modulus 2 3 (Duplex.oracle ⟨p⟩ tag' (pre ++ [op]) 48) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,rounds_end,
      pre,stackingPrefix,statementOps,statement,roundSuffix,reqα,reqβ,reqγ,Transcript.absorb,op,squeeze,absorb,
      List.flatMap_def,List.append_assoc]
    rfl
  have full : st.squeezePos = Fin.last 12 := by
    simp [st,stackingState,stackingPrefix,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  have step := squeeze_step p tag' pre op 6 rfl
  rw [address,Duplex.oracle,step]
  change sampleEs Modulus 2 3 ((Duplex.bytesOfElems ((RoK.Duplex.squeeze st 6).run p).1).take 48) = _
  rw [CheckpointLambdaBlock.squeezeSix _ full,RoK.OracleComp.run]
  rw [show ((pure (List.ofFn (CheckpointLambdaBlock.lambdaWords (p st.block)),atPos (p st.block) 6) : RoK.OracleComp Block Block _).run p) = _ from RoK.OracleComp.run_pure' _ _]
  change sampleEs Modulus 2 3 ((Duplex.bytesOfElems (List.ofFn (CheckpointLambdaBlock.lambdaWords (p st.block)))).take 48) = _
  refine (Circuit.sampleEs_pairE (r := 2) (by rw [Params.v1Modulus_eq]; decide) 3 _ (by simp)).trans ?_
  funext i
  fin_cases i <;> rfl

noncomputable def stackingCalls (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app (List.ofFn k.seed))) ((stackingPrefix k g p).map Duplex.opOf)

open HistoryAddressPrefixes in
theorem through_stacking (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) (after : Transcript) :
    let x := (stackingState k g p).block
    (stackingCalls k g p).trace p ++ [(x,p x)] <+:
      (RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app (List.ofFn k.seed)))
        ((stackingPrefix k g p ++ squeeze "sum/lambda" kindE 3 :: after).map Duplex.opOf)).trace p := by
  intro x
  let t := tag k.app (List.ofFn k.seed)
  let a := stackingCalls k g p
  have state : (a.run p).1 = stackingState k g p := by
    exact congrArg Prod.fst (Duplex.run_eq ⟨p⟩ t (stackingPrefix k g p)).symm
  have full : (a.run p).1.squeezePos = Fin.last 12 := by
    rw [state]
    simp [stackingState,stackingPrefix,Duplex.run,List.foldl_append,Duplex.step,Duplex.opOf,absorb,RoK.Duplex.step,RoK.Duplex.absorb]
    rfl
  change _ <+: (RoK.Duplex.run (r := 12) (Duplex.rootOf t)
    ((stackingPrefix k g p ++ squeeze "sum/lambda" kindE 3 :: after).map Duplex.opOf)).trace p
  rw [List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  change _ <+: a.trace p ++ _
  rw [List.map_cons,List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  have op : Duplex.opOf (q := Modulus) (squeeze "sum/lambda" kindE 3) = .squeeze 6 := rfl
  rw [op]
  have call : (RoK.Duplex.step (a.run p) (.squeeze 6)).trace p = [(x,p x)] := by
    simp only [RoK.Duplex.step,RoK.OracleComp.trace_map]
    rw [CheckpointLambdaBlock.squeezeSix _ full]
    rw [RoK.OracleComp.trace]
    change ((a.run p).1.block,p (a.run p).1.block) :: [] = _
    rw [state]
  change _ <+: a.trace p ++ ((RoK.Duplex.step (a.run p) (.squeeze 6)).trace p ++ _)
  rw [call]
  rw [← List.append_assoc]
  exact List.prefix_append ..

open HistoryAddressPrefixes in
theorem stacking_trace (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let x := (stackingState k g p).block
    (stackingCalls k g p).trace p ++ [(x,p x)] <+: foldTrace k g (CheckpointComputeTrace.finalSuffix k g) p := by
  intro x
  let after := [absorb "sum/claims" g.proof.claimBytes,squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1,
    absorb "fold/F" (RqC.encodeVec g.proof.F),squeeze "fold/alpha" kindC 1,squeeze "fold/c" kindC 1]
  have splitOps : statementOps k g p ++ CheckpointComputeTrace.finalSuffix k g =
      stackingPrefix k g p ++ (squeeze "sum/lambda" kindE 3 :: after) := by
    simp [stackingPrefix,CheckpointComputeTrace.finalSuffix,blocks,roundSuffix,reqα,reqβ,reqγ,
      after,squeeze,List.flatMap_def,List.append_assoc]
  change _ <+: (RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app (List.ofFn k.seed)))
    ((statementOps k g p ++ CheckpointComputeTrace.finalSuffix k g).map Duplex.opOf)).trace p
  rw [splitOps]
  exact through_stacking k g p after

section
open RoK SelectedCheckpoint PermQuery CheckpointPresetReturn CheckpointChainOrigin CheckpointDigestTiming CheckpointOriginalFoldTrace

theorem recorded_before (h : CheckpointInitialWalk.History) (A : CheckpointOriginalFoldTrace.Producer)
    (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (ordered : (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).Sublist (newForward h (A.trace (answer p))))
    (cp : Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (stackingState k f p).block A h).run (answer p) = .found cp) :
    ∀ e ∈ (stackingCalls k f p).trace p, e ∈ cp.before := by
  let x := (stackingState k f p).block
  obtain ⟨pre,rest,split,hist,fresh⟩ := cut h p x A cp found
  have sub := (stacking_trace k f p).sublist.trans ordered
  rw [split] at sub
  have prior := earlier h pre rest _ x (p x) (hist ▸ fresh) sub
  exact fun e he => hist.symm ▸ CheckpointDigestPrefix.forward_known _ _ _ (prior.subset he)

set_option maxRecDepth 8192 in
theorem stacking_replay (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance : ℕ)
    (p : Equiv.Perm Block) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p)) allowance).run p = true)
    (decoded : Kind14Arguments.decode (A.run (answer p)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := (stackingState k f p).block
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p) = .found cp →
      (∀ e ∈ (stackingCalls k f p).trace p, e ∈ cp.before) →
      ∀ q : Equiv.Perm Block, Agrees q cp.before →
        stackingPrefix k f q = stackingPrefix k f p ∧
        (∀ e ∈ (stackingCalls k f p).trace p, q e.1 = e.2) ∧
        (verifierChallenges k f q).lam = CheckpointLambdaUniform.triples (q x) := by
  intro k f x cp found logged q kept
  obtain ⟨pr,rest,split,hist,_⟩ := cut h p x A cp found
  let prior := (stackingCalls k f p).trace p
  obtain ⟨tail,parts⟩ := stacking_trace k f p
  have preserved : ∀ e ∈ prior, q e.1 = e.2 := fun e he => kept e (logged e he)
  obtain ⟨a,first,_⟩ := CheckpointSetupAddress.physical_first (fileStatement k.app (List.ofFn k.seed) f)
    ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p) (by rw [CheckpointTargetTrace.terminal_words]; rfl)
    (Duplex.rootOf (tag k.app (List.ofFn k.seed))) p (roundSuffix k f ++ [HistoryAddressPrefixes.absorb "sum/values" f.proof.valueBytes])
  have head : prior.head? = some (a,p a) := by
    simpa only [prior,stackingCalls,stackingPrefix,statementOps,statement,List.append_assoc] using first
  have old : a ∈ dom (known h pr) := List.mem_toFinset.mpr (List.mem_map.mpr
    ⟨_,hist ▸ logged _ (List.mem_of_mem_head? head),rfl⟩)
  have start : (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).head? = some (a,p a) := by
    rw [← parts,List.head?_append,List.head?_append]
    change (prior.head?.or _).or _ = _
    rw [head]
    rfl
  have fixed (src : DigestSource) : (CheckpointDigestPrefix.computation src k f).run q =
      (CheckpointDigestPrefix.computation src k f).run p := by
    by_contra ne
    exact stable src ⟨pass,s,c,proof,decoded,read,has,pr,_,a,q,split,start,old,hist ▸ kept,ne⟩
  have pp : (Kind14RetryProgram.keyWords k).run q = (Kind14RetryProgram.keyWords k).run p := by
    simp only [Kind14RetryProgram.keyWords,RoK.OracleComp.run_map]
    have eq := fixed .setup
    simp only [CheckpointDigestPrefix.computation,CheckpointDigestPrefix.root,CheckpointDigestPrefix.words] at eq
    rw [eq]
  have dg : (digest f.running).run q = (digest f.running).run p := by
    simpa only [CheckpointDigestPrefix.computation,CheckpointDigestPrefix.root,CheckpointDigestPrefix.words,digest] using fixed .running
  have sameOps : stackingPrefix k f q = stackingPrefix k f p := by simp only [stackingPrefix,statementOps,pp,dg]
  refine ⟨sameOps,preserved,?_⟩
  rw [stacking_reply]
  have eq := (CheckpointFinalBlock.replay_trace (stackingCalls k f p) p q preserved).1
  have state : stackingState k f q = stackingState k f p := by
    simp only [stackingState,sameOps,Duplex.run_eq]
    exact congrArg Prod.fst eq
  rw [state]

end

open HistoryAddressPrefixes in
theorem preserved_readings (k : KeyInput) (g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (same : stackingPrefix k g q = stackingPrefix k g p)
    (kept : ∀ e ∈ (stackingCalls k g p).trace p, q e.1 = e.2) :
    ∀ u w, candidateReadings k g q u w = candidateReadings k g p u w := by
  let t := tag k.app (List.ofFn k.seed)
  have replies (pre : Transcript) (size : ℕ) (earlier : pre <+: stackingPrefix k g p) :
      Duplex.oracle ⟨q⟩ t pre size = Duplex.oracle ⟨p⟩ t pre size := by
    obtain ⟨tail,split⟩ := earlier
    let calls := RoK.Duplex.run (r := 12) (Duplex.rootOf t) (pre.map Duplex.opOf)
    have sub : (calls.trace p) <+: (stackingCalls k g p).trace p := by
      rw [stackingCalls,←split,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
      exact List.prefix_append ..
    have replay := (CheckpointFinalBlock.replay_trace calls p q (fun e he => kept e (sub.subset he))).1
    simp only [Duplex.oracle,Duplex.run_eq]
    exact congrArg (fun v => (Duplex.bytesOfElems v.2).take size) replay
  let start := statementOps k g p
  have stEq : statementOps k g q = start := List.append_cancel_right (List.append_cancel_right same)
  have beta := replies (start ++ [reqα,reqβ]) 96 (by
    refine ⟨reqγ :: g.proof.roundBytes.flatMap roundOps ++ [absorb "sum/values" g.proof.valueBytes],?_⟩
    simp [stackingPrefix,roundSuffix,start,List.append_assoc])
  have init (v : Equiv.Perm Block) : (verifierChallenges k g v).βlo =
      sampleEs Modulus 2 6 (Duplex.oracle ⟨v⟩ t (statementOps k g v ++ [reqα,reqβ]) 96) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,statementOps,
      statement,reqα,reqβ,squeeze,List.append_assoc]; rfl
  have beq := (init q).trans (by rw [stEq,beta,←init p])
  have rho (v : Equiv.Perm Block) (j : Fin 25) : (verifierChallenges k g v).ρ j =
      sampleE Modulus 2 (Duplex.oracle ⟨v⟩ t (CheckpointRound.extend (statementOps k g v ++ [reqα,reqβ,reqγ])
        (g.proof.roundBytes.take (j.val+1))) 16) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze]
    apply CheckpointRound.sample_at
    simp [StackProof.roundBytes]
  have req : (verifierChallenges k g q).ρ = (verifierChallenges k g p).ρ := by
    funext j
    rw [rho,rho,stEq]
    apply congrArg
    apply replies
    refine ⟨(g.proof.roundBytes.drop (j.val+1)).flatMap roundOps ++ [absorb "sum/values" g.proof.valueBytes],?_⟩
    simp only [CheckpointRound.extend,stackingPrefix,roundSuffix,start,List.flatMap_def,List.append_assoc]
    congr 2
    rw [←List.append_assoc,←List.flatten_append,←List.map_append,List.take_append_drop]
  intro u w
  simp only [candidateReadings,beq,req]

noncomputable def sideReadings (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) (fresh : Bool) :=
  if fresh then candidateReadings k g p 1 0 else
    candidateReadings k g p g.running.u.toRq (fun j => (g.witness j).toRq)

open CheckpointValueMix CheckpointFullOutput CheckpointChainOrigin RoK SelectedCheckpoint PermQuery CheckpointOriginalFoldTrace in
set_option maxRecDepth 8192 in
theorem recorded_stacking_root (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance : ℕ)
    (p : CheckpointInitialAverage.Worlds h) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p.val)) allowance).run p.val = true)
    (decoded : Kind14Arguments.decode (A.run (answer p.val)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p.val) (side : Bool) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := (stackingState k f p.val).block
    let claimed := if side then f.proof.v1 else f.proof.v0
    claimed ≠ sideReadings k f p.val side →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp →
      (∀ e ∈ (stackingCalls k f p.val).trace p.val, e ∈ cp.before) → cp.before.length < Modulus^16 →
      (𝔼 q : Completion cp.before, if mix k.app (List.ofFn k.seed) (verifierChallenges k f q.val).lam claimed =
        mix k.app (List.ofFn k.seed) (verifierChallenges k f q.val).lam (sideReadings k f q.val side)
        then (1:ℝ) else 0) ≤ CheckpointLambdaUniform.rootLoss cp.before.length := by
  intro k f x claimed different cp found logged room
  obtain ⟨agrees,fresh⟩ : Agrees p.val cp.before ∧ x ∉ cp.before.map Prod.fst := by
    unfold SelectedCheckpoint.inspect at found
    split at found
    · simp only [RoK.OracleComp.run_pure'] at found
      cases found
    next free =>
      obtain ⟨old,unseen,_⟩ := located x A h p.val p.property free cp found
      exact ⟨old,unseen⟩
  let ref : Completion cp.before := ⟨p.val,agrees⟩
  let anchor : Unused cp.before := ⟨p.val x,current_unused fresh ref⟩
  let original := sideReadings k f p.val side
  let stat (b : Block) := if mix k.app (List.ofFn k.seed) (CheckpointLambdaUniform.triples b) claimed =
      mix k.app (List.ofFn k.seed) (CheckpointLambdaUniform.triples b) original then (1:ℝ) else 0
  have law (q : Completion cp.before) := stacking_replay h z A allowance p.val s c proof pass decoded read has stable
    cp found logged q.val q.property
  have fixed (q : Completion cp.before) : sideReadings k f q.val side = original := by
    obtain ⟨ops,kept,_⟩ := law q
    simp only [original,sideReadings,preserved_readings k f p.val q.val ops kept]
  have lam (q : Completion cp.before) : (verifierChallenges k f q.val).lam = CheckpointLambdaUniform.triples (q.val x) := (law q).2.2
  simp_rw [fixed,lam]
  change (𝔼 q : Completion cp.before, stat (q.val x)) ≤ _
  rw [independent fresh anchor]
  let : Nonempty (Reference x anchor.val cp.before) := ⟨((split fresh anchor) ref).1⟩
  apply Finset.expect_le Finset.univ_nonempty
  intro r _
  change (𝔼 y : Unused cp.before, stat (replace r.val x y.val x)) ≤ _
  simp_rw [replace_at]
  exact CheckpointLambdaUniform.unused_root k.app _ claimed original different cp.before _ le_rfl room

open CheckpointValueMix CheckpointFullOutput CheckpointChainOrigin RoK SelectedCheckpoint PermQuery CheckpointOriginalFoldTrace in
set_option maxRecDepth 8192 in
theorem original_stacking_root (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance : ℕ)
    (p : CheckpointInitialAverage.Worlds h) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p.val)) allowance).run p.val = true)
    (decoded : Kind14Arguments.decode (A.run (answer p.val)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p.val) (side : Bool) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := (stackingState k f p.val).block
    let claimed := if side then f.proof.v1 else f.proof.v0
    claimed ≠ sideReadings k f p.val side →
    (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p.val).Sublist (newForward h (A.trace (answer p.val))) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp → cp.before.length < Modulus^16 →
      (𝔼 q : Completion cp.before, if mix k.app (List.ofFn k.seed) (verifierChallenges k f q.val).lam claimed =
        mix k.app (List.ofFn k.seed) (verifierChallenges k f q.val).lam (sideReadings k f q.val side)
        then (1:ℝ) else 0) ≤ CheckpointLambdaUniform.rootLoss cp.before.length := by
  intro k f x claimed different ordered cp found room
  exact recorded_stacking_root h z A allowance p s c proof pass decoded read has stable side different cp found
    (recorded_before h A k f p.val ordered cp found) room

end ProtogaLattice.Exec.IVC.CheckpointOriginalStack
