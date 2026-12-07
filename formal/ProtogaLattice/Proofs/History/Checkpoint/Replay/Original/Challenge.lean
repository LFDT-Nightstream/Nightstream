import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.FoldTrace
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Accumulator
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Prediction

/-! # The final physical reply for a fixed submitted opening -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalChallenge
open Protocols Protocols.IVC Math AdaptiveFoldGame LaneCost Kind14History CheckpointPermutation
  CheckpointBlockExposure CheckpointRoundOrder CheckpointTargetCheck CheckpointFinalBlock
  CheckpointOriginalFoldTrace HistoryFoldCollision OracleComp OracleSpec
open scoped Matrix Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus

noncomputable def foldPrefix (k : KeyInput) (f : FoldClaim k.lane.types) (pp : FramedStateHash.Words)
    (acc : List (Fin Params.v1Modulus)) : Transcript :=
  let st := {fileStatement k.app (List.ofFn k.seed) f with pp := Duplex.bytesOfElems (List.ofFn pp)}
  let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems acc}
  (LaneFinalFork.before X st f.proof).dropLast.dropLast

noncomputable def pre (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  foldPrefix k f ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p)

noncomputable def site (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Block :=
  CheckpointFinalBlock.input p (tag k.app (List.ofFn k.seed)) (pre k f p) (RqC.encodeVec f.proof.F)

private theorem before_oracle {q r N κ lo hi rows stack t w kh J : ℕ} [NeZero q]
    (X : LaneHash q r N κ lo hi rows stack t) (st : LaneStatement q r N κ lo hi rows stack t w)
    (π : StackProof q r N lo hi kh kh J t) (H : Transcript → ℕ → List UInt8) :
    LaneFinalFork.before (LaneReplyFork.withOracle X H) st π = LaneFinalFork.before X st π := by
  apply List.append_cancel_right (bs := [LaneFinalFork.request])
  rw [CheckpointObserved.final_ops,CheckpointObserved.final_ops]
  rfl

theorem final_pair (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (verifierChallenges k f p).αF = CheckpointFinalEntry.decode (alphaWords (p (site k f p))) ∧
    (verifierChallenges k f p).c = CheckpointFinalEntry.decode (finalWords (p (site k f p))) := by
  let seed := List.ofFn k.seed
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn ((Kind14RetryProgram.keyWords k).run p))}
  let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems ((digest f.running).run p)}
  let H := CheckpointBlockLeaf.leafOracle k.app seed p
  let Y := LaneReplyFork.withOracle X H
  have addr : LaneFinalFork.before Y st f.proof = pre k f p ++ [HistoryAddressPrefixes.absorb "fold/F" (RqC.encodeVec f.proof.F),
      HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1] := by
    rw [show LaneFinalFork.before Y st f.proof = LaneFinalFork.before X st f.proof from before_oracle X st f.proof H]
    change LaneFinalFork.before X st f.proof = (LaneFinalFork.before X st f.proof).dropLast.dropLast ++ _
    simp [LaneFinalFork.before,Transcript.absorb,Transcript.squeeze,
      HistoryAddressPrefixes.absorb,HistoryAddressPrefixes.squeeze,List.append_assoc]
  constructor
  · change sampleChallenge _ _ (Y.toFS.oracle (LaneFinalFork.before Y st f.proof) 40) = _
    rw [LaneReplyFork.withOracle_reads,addr]
    change sampleChallenge _ _ (Duplex.oracle ⟨p⟩ (tag k.app seed) _ 40) = _
    rw [(requests p (tag k.app seed) (pre k f p) (RqC.encodeVec f.proof.F)).1 40]
    rw [List.take_of_length_le (by simp [Circuit.length_bytesOfElems])]
    exact sampleChallenge_elems (by rw [Params.v1Modulus_eq]; decide) _
  · change sampleChallenge _ _ (Y.toFS.oracle (LaneFinalFork.before Y st f.proof ++ [LaneFinalFork.request]) 40) = _
    rw [addr,show Y.toFS.oracle = H from LaneReplyFork.withOracle_reads _ _]
    change sampleChallenge _ _ (Duplex.oracle ⟨p⟩ (tag k.app seed) _ 40) = _
    rw [(requests p (tag k.app seed) (pre k f p) (RqC.encodeVec f.proof.F)).2 40]
    rw [List.take_of_length_le (by simp [Circuit.length_bytesOfElems])]
    exact sampleChallenge_elems (by rw [Params.v1Modulus_eq]; decide) _

theorem final_reply (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (verifierChallenges k f p).c = CheckpointFinalEntry.decode (finalWords (p (site k f p))) :=
  (final_pair k f p).2

theorem verified (z : Seed) (bs : List Bool) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (decoded : Kind14Arguments.decode bs = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (p : Equiv.Perm Block) (allowance : ℕ) (accept : (inspect z bs allowance).run p = true) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    ∃ u, evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u ∧ k.lane.finalCheck c.steps u proof.decider ∧
      (runLog (answers p) (CheckpointSetupFold.compute k f)).length ≤ allowance := by
  intro k f
  simp only [inspect,decoded,read,has,RoK.OracleComp.run_map] at accept
  rw [CheckpointSetupFold.limited_run] at accept
  split at accept
  next fits =>
    cases out : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) with
    | none => rw [out] at accept; contradiction
    | some u =>
      rw [out] at accept
      exact ⟨u,rfl,of_decide_eq_true accept,fits⟩
  next => contradiction

set_option maxRecDepth 8192 in
theorem bounded_output (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (u : k.lane.types.Running) (W : k.lane.types.RunningWitness) (bound : ℕ)
    (out : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u)
    (ok : laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key bound u W = true)
    (small : bound ≤ 16384) :
    HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f
      (CheckpointSavedPair.leaf k (finalWords (p (site k f p))) W) := by
  have rel := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key _ _ _).mp ok
  refine ⟨?_,rel.1.trans ?_,rel.2.1.trans ?_⟩
  · rw [Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by rw [Params.v1Modulus_eq]; decide) _
  · rw [computed_output k f p u out]
    funext i
    simp only [toLaneAcc,laneOut,withTab₂,execVerifier,pointFoldInput,fileStatement,
      Pi.add_apply,Pi.smul_apply,smul_eq_mul,RqC.toRq_add,RqC.toRq_mul,final_reply]
    rfl
  · exact small

theorem inner_bounded (k : KeyInput) (f g : FoldClaim k.lane.types) (p : Equiv.Perm Block) {u}
    (replayed : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k g) = some u)
    (opened : (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness)
    (statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f) :
    HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn k.seed) f
      (CheckpointSavedPair.leaf k (finalWords (p (site k g p))) g.witness) := by
  have bound := bounded_output k g p u g.witness _ replayed opened (HistoryAdaptiveFork.ChosenFile.gamma_bound _)
  have acc : g.running = f.running := congrArg (fun st => st.acc) statement
  have cm : g.fresh.1 = f.fresh.1 := congrArg (fun st => st.fresh) statement
  unfold HistoryAdaptiveFork.ChosenFile.Bounded at bound ⊢
  rwa [acc,cm] at bound

theorem bounded (z : Seed) (bs : List Bool) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (decoded : Kind14Arguments.decode bs = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (p : Equiv.Perm Block) (allowance : ℕ) (accept : (inspect z bs allowance).run p = true) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    HistoryAdaptiveFork.ChosenFile.Bounded k.app (List.ofFn z) f (CheckpointSavedPair.leaf k (finalWords (p (site k f p))) proof.decider) := by
  intro k f
  obtain ⟨u,out,strict,_⟩ := verified z bs s c proof decoded read has p allowance accept
  apply bounded_output k f p u proof.decider _ out strict.2
  have depth := strict.1
  change c.steps ≤ 64 at depth
  change c.steps * 128 * (2-1) ≤ 16384
  omega

set_option maxRecDepth 8192 in
theorem predicts (z : Seed) (bs : List Bool) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (decoded : Kind14Arguments.decode bs = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (p : Equiv.Perm Block) (allowance : ℕ) (accept : (inspect z bs allowance).run p = true) (nonzero : proof.fresh.1 ≠ 0) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    CheckpointSavedPrediction.predicts k (f,proof.decider) (finalWords (p (site k f p))) :=
  ⟨nonzero,bounded z bs s c proof decoded read has p allowance accept⟩

open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint (Program)
open CheckpointSavedPrediction (score)
open CheckpointFinalEntry (decode)
open Finset Fintype CheckpointFullOutput
open scoped BigOperators

noncomputable def selectInput (k : KeyInput) (f : FoldClaim k.lane.types) : RoK.OracleComp Block Block Block := do
  let pp ← Kind14RetryProgram.keyWords k
  let acc ← digest f.running
  (fun out => out.1.block) <$> absorbProgram (tag k.app (List.ofFn k.seed)) (foldPrefix k f pp acc) (RqC.encodeVec f.proof.F)

attribute [local irreducible] absorbProgram foldPrefix CheckpointFinalBlock.input Kind14RetryProgram.keyWords digest in
theorem select_value (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (selectInput k f).run p = site k f p := by
  rw [selectInput,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.run_map]
  have value (tag : Fin Params.v1Modulus × Fin Params.v1Modulus) (tr : Transcript) (payload : List UInt8) :
      ((absorbProgram tag tr payload).run p).1.block = CheckpointFinalBlock.input p tag tr payload := by
    have law := CheckpointBlockWork.absorb_value p tag tr payload
    rw [RoK.OracleComp.run_mapQuery,RoK.OracleComp.run_map] at law
    exact law
  unfold site pre
  exact value (tag k.app (List.ofFn k.seed)) _ (RqC.encodeVec f.proof.F)

attribute [local irreducible] laneStatementTranscript Kind14RetryProgram.keyWords digest RoK.Duplex.run CheckpointComputeTrace.finalSuffix in
theorem final_transcript (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let seed := List.ofFn k.seed
    let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn ((Kind14RetryProgram.keyWords k).run p))}
    let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems ((digest f.running).run p)}
    let payload := RqC.encodeVec f.proof.F
    let ops := pre k f p ++ [HistoryAddressPrefixes.absorb "fold/F" payload]
    laneStatementTranscript X.digest st ++ CheckpointComputeTrace.finalSuffix k f =
      ops ++ [HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1,LaneFinalFork.request] := by
  intro seed st X payload ops
  have addr : LaneFinalFork.before X st f.proof = ops ++ [HistoryAddressPrefixes.squeeze "fold/alpha" kindC 1] := by
    change LaneFinalFork.before X st f.proof = ((LaneFinalFork.before X st f.proof).dropLast.dropLast ++ _) ++ _
    simp [LaneFinalFork.before,Transcript.absorb,Transcript.squeeze,HistoryAddressPrefixes.absorb,
      HistoryAddressPrefixes.squeeze,payload,List.append_assoc]
  rw [CheckpointComputeTrace.finalSuffix,←CheckpointObserved.final_ops X st f.proof,addr,List.append_assoc]
  rfl

attribute [local irreducible] laneStatementTranscript Kind14RetryProgram.keyWords digest RoK.Duplex.run CheckpointComputeTrace.finalSuffix in
theorem select_length (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ((selectInput k f).trace p).length ≤ (runLog (answers p) (CheckpointSetupFold.compute k f)).length := by
  let seed := List.ofFn k.seed
  let payload := RqC.encodeVec f.proof.F
  have shorter : ((absorbProgram (tag k.app seed) (pre k f p) payload).trace p).length ≤
      (CheckpointSetupProjection.foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).length := by
    unfold CheckpointSetupProjection.foldTrace
    dsimp only
    rw [final_transcript k f p,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace,List.length_append]
    simp only [absorbProgram,RoK.Duplex.run]
    exact Nat.le_add_right _ _
  apply le_trans _ (CheckpointComputeTrace.final_trace_length k f p)
  simp only [selectInput,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,List.length_append]
  dsimp only [pre,seed,payload] at shorter
  omega

noncomputable def select (z : Seed) (bs : List Bool) (cap : ℕ) : RoK.OracleComp Block Block (Option Block) :=
  match Kind14Arguments.decode bs with
  | none => pure none
  | some s =>
    match s.read z with
    | none => pure none
    | some c =>
      match c.proof with
      | none => pure none
      | some proof => CheckpointPairFuel.cutoff cap (some <$> selectInput (s.key z) (CheckpointOriginalFoldTrace.input (s.key z) c.steps proof))

theorem select_calls (z : Seed) (bs : List Bool) (cap : ℕ) : (select z bs cap).QueryBound cap := by
  unfold select
  split
  · exact .pure _ _
  · split
    · exact .pure _ _
    · split
      · exact .pure _ _
      · exact CheckpointPairFuel.cutoff_bound _ _

theorem select_accept (z : Seed) (bs : List Bool) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (decoded : Kind14Arguments.decode bs = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (p : Equiv.Perm Block) (allowance : ℕ) (ok : (inspect z bs allowance).run p = true) :
    (select z bs allowance).run p = some (site (s.key z) (CheckpointOriginalFoldTrace.input (s.key z) c.steps proof) p) := by
  let k := s.key z
  let f := CheckpointOriginalFoldTrace.input k c.steps proof
  obtain ⟨_,_,_,len⟩ := verified z bs s c proof decoded read has p allowance ok
  have enough : (((some <$> selectInput k f) : RoK.OracleComp Block Block _).trace p).length ≤ allowance := by
    rw [RoK.OracleComp.trace_map]
    exact (select_length k f p).trans len
  simp only [select,decoded,read,has]
  rw [CheckpointPairFuel.cutoff_value p allowance _ enough,RoK.OracleComp.run_map,select_value]

private def firstTest (z : Seed) (bs : List Bool) (allowance : ℕ) (x : Option Block)
    (h : Hist Block) (p : Equiv.Perm Block) : Prop :=
  ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) (a : Block),
    Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧ proof.fresh.1 ≠ 0 ∧
    x = some a ∧ a ∉ h.map Prod.fst ∧ a = site (s.key z) (CheckpointOriginalFoldTrace.input (s.key z) c.steps proof) p ∧
    (inspect z bs allowance).run p = true

noncomputable def locate (z : Seed) (A : Producer) (cap : ℕ) : Program Block (List Bool × Option Block) :=
  A.bind fun bs => (fun x => (bs,x)) <$> (select z bs cap).mapQuery Sum.inl

private theorem fixed_rate (z : Seed) (bs : List Bool) (allowance bound : ℕ) (x : Option Block)
    (h : Hist Block) (ref : Completion h) (fits : h.length ≤ bound) (room : bound < Params.v1Modulus^16) :
    (𝔼 p : Completion h, if firstTest z bs allowance x h p.val then (1:ℝ) else 0) ≤
      ((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-bound : ℕ)) := by
  let : Nonempty (Completion h) := ⟨ref⟩
  by_cases existsHit : ∃ p : Completion h, firstTest z bs allowance x h p.val
  · obtain ⟨p,s,c,proof,a,decoded,read,has,nonzero,selected,fresh,_,_⟩ := existsHit
    let k := s.key z
    let row := (CheckpointOriginalFoldTrace.input k c.steps proof,proof.decider)
    apply le_trans _ ((CheckpointSavedPrediction.fresh_prediction k row h ref a fresh (fits.trans_lt room)).trans ?_)
    · apply expect_le_expect; intro q _
      by_cases ok : firstTest z bs allowance x h q.val
      · obtain ⟨r,d,v,b,rd,dc,pc,ne,xb,_,siteEq,yes⟩ := ok
        cases Option.some.inj (decoded.symm.trans rd)
        cases Option.some.inj (read.symm.trans dc)
        cases Option.some.inj (has.symm.trans pc)
        cases Option.some.inj (selected.symm.trans xb)
        have prediction := predicts z bs s c proof decoded read has q.val allowance yes ne
        rw [ite_eq_left (siteEq ▸ prediction : CheckpointSavedPrediction.predicts k row (finalWords (q.val a)))]
        split <;> norm_num
      · rw [ite_eq_right ok]; split <;> norm_num
    · apply mul_le_mul_of_nonneg_left _ (by positivity)
      apply div_le_div_of_nonneg_left (by positivity) (by exact_mod_cast Nat.sub_pos_of_lt room)
      exact_mod_cast Nat.sub_le_sub_left fits (Params.v1Modulus^16)
  · simp only [not_exists] at existsHit
    simp only [ite_eq_right (existsHit _),Fintype.expect_const]
    positivity

private theorem fresh_rate (z : Seed) (A : Producer) (queries cap allowance : ℕ) (budget : A.QueryBound queries)
    (h : Hist Block) (ref : Completion h) (room : h.length + (queries+cap) < Params.v1Modulus^16) :
    let probe := locate z A cap
    let N := h.length + (queries+cap)
    (𝔼 p : Completion h, let v := probe.run (answer p.val)
      if firstTest z v.1 allowance v.2 (RoK.known h (probe.trace (answer p.val))) p.val then (1:ℝ) else 0) ≤
      ((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-N : ℕ)) := by
  intro probe N
  let test := fun (v : List Bool × Option Block) m q => if firstTest z v.1 allowance v.2 m q then (1:ℝ) else 0
  have calls : probe.QueryBound (queries+cap) := budget.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    fun bs _ => ((select_calls z bs cap).mapQuery Sum.inl).map
  have rate := CheckpointSavedPrediction.terminal_bound test N _ (fun v m w fits => fixed_rate z v.1 allowance N v.2 m w fits room)
    probe _ calls h ref le_rfl
  simpa only [CheckpointSavedPrediction.score_value,test] using rate

def FreshAccepted (h : Hist Block) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block) : Prop :=
  let bs := A.run (answer p)
  (inspect z bs allowance).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
      (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧ proof.fresh.1 ≠ 0 ∧
      site (s.key z) (CheckpointOriginalFoldTrace.input (s.key z) c.steps proof) p ∉
        (RoK.known h ((locate z A allowance).trace (answer p))).map Prod.fst

theorem original_fresh_rate (z : Seed) (A : Producer) (queries allowance : ℕ) (budget : A.QueryBound queries)
    (h : Hist Block) (ref : Completion h) (room : h.length + (queries+allowance) < Params.v1Modulus^16) :
    let N := h.length + (queries+allowance)
    (𝔼 p : Completion h, if FreshAccepted h z A allowance p.val then (1:ℝ) else 0) ≤
      ((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-N : ℕ)) := by
  intro N
  apply le_trans _ (fresh_rate z A queries allowance allowance budget h ref room)
  apply expect_le_expect
  intro p _
  by_cases hit : FreshAccepted h z A allowance p.val
  · obtain ⟨ok,s,c,proof,decoded,read,has,nonzero,fresh⟩ := hit
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let bs := A.run (answer p.val)
    have sel := select_accept z bs s c proof decoded read has p.val allowance ok
    have result : (locate z A allowance).run (answer p.val) = (bs,some (site k f p.val)) := by
      rw [locate,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,RoK.OracleComp.run_mapQuery]
      exact congrArg (bs,·) sel
    rw [result,ite_eq_left (show firstTest z bs allowance (some (site k f p.val)) _ p.val from
      ⟨s,c,proof,_,decoded,read,has,nonzero,rfl,fresh,rfl,ok⟩)]
    split <;> norm_num
  · rw [ite_eq_right hit]; dsimp only; split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointOriginalChallenge
