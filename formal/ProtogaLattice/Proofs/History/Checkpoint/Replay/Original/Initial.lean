import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Stack

/-! # The first sumcheck test of the original file under replayed digests -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalInitial
open LaneCost Protocols.IVC AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointSetupProjection
  CheckpointRoundOrder CheckpointInitialBlock CheckpointBlockExposure CheckpointInitialUniform
  CheckpointTargetCheck Finset
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Modulus" => Params.v1Modulus

open CheckpointOriginalStack

noncomputable def initialState (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  (Duplex.run ⟨p⟩ (tag k.app (List.ofFn k.seed)) (statementOps k f p)).1

attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords digest fileStatement RoK.Duplex.squeeze RoK.OracleComp.run
set_option maxRecDepth 8192 in
theorem challenges (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let r := CheckpointInitialWalk.rates p (initialState k f p).block
    let ch := verifierChallenges k f p
    ch.α = (pack r).1 ∧ ch.βlo = (pack r).2.1 ∧ ch.γ = (pack r).2.2.1 := by
  intro r ch
  let st := initialState k f p
  let pre := statementOps k f p
  let tag' := tag k.app (List.ofFn k.seed)
  let H := Duplex.oracle ⟨p⟩ tag'
  let ta := pre ++ [reqα]
  let tb := ta ++ [reqβ]
  let tg := tb ++ [reqγ]
  have full : st.squeezePos = Fin.last 12 := by
    simp only [st,initialState,statementOps,statement,laneStatementTranscript,laneStatementAbsorbs]
    split <;> simp [Duplex.run,Transcript.absorb,Duplex.step,Duplex.opOf,RoK.Duplex.step,RoK.Duplex.absorb] <;> rfl
  have ea := squeeze_step p tag' pre reqα 50 rfl
  change Duplex.run ⟨p⟩ tag' ta =
    (((RoK.Duplex.squeeze st 50).run p).2,((RoK.Duplex.squeeze st 50).run p).1) at ea
  have eb := squeeze_step p tag' ta reqβ 12 rfl
  change Duplex.run ⟨p⟩ tag' tb = _ at eb
  have eg := squeeze_step p tag' tb reqγ 2 rfl
  rw [ea] at eb
  rw [eb] at eg
  obtain ⟨u,v,w⟩ := contiguous p st full
  change ((RoK.Duplex.squeeze st 50).run p).1 = alphaWords r at u
  change ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 50).run p).2 12).run p).1 = betaWords r at v
  change ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze ((RoK.Duplex.squeeze st 50).run p).2 12).run p).2 2).run p).1 = gammaWords r at w
  obtain ⟨a,b,g⟩ := decoded r
  simp only [ch,verifierChallenges,laneChallenges,Transcript.squeeze,LaneReplyFork.withOracle_reads]
  change sampleEs Modulus 2 25 (H ta 400) = _ ∧ sampleEs Modulus 2 6 (H tb 96) = _ ∧ sampleE Modulus 2 (H tg 16) = _
  have reply (tr : Transcript) (n : ℕ) : H tr n = (Duplex.bytesOfElems (Duplex.run ⟨p⟩ tag' tr).2).take n := rfl
  have ra : H ta 400 = (Duplex.bytesOfElems (alphaWords r)).take 400 := by
    rw [reply,ea]
    exact congrArg (fun xs => (Duplex.bytesOfElems xs).take 400) u
  have rb : H tb 96 = (Duplex.bytesOfElems (betaWords r)).take 96 := by
    rw [reply,eb]
    exact congrArg (fun xs => (Duplex.bytesOfElems xs).take 96) v
  have rg : H tg 16 = (Duplex.bytesOfElems (gammaWords r)).take 16 := by
    rw [reply,eg]
    exact congrArg (fun xs => (Duplex.bytesOfElems xs).take 16) w
  rw [ra,rb,rg]
  exact ⟨a,b,g⟩

open Kind14History CheckpointOriginalSite CheckpointFinalBlock CheckpointZeroFresh CheckpointInitialWalk

noncomputable def readFold (z : Seed) (bs : List Bool) : Option ((k : KeyInput) × FoldClaim k.lane.types) := do
  let s ← Kind14Arguments.decode bs
  let c ← s.read z
  let f ← c.proof
  if c.steps = 0 then none else some ⟨s.key z,CheckpointOriginalFoldTrace.input (s.key z) c.steps f⟩

theorem readFold_seed {z : Seed} {bytes : List Bool} {k : KeyInput} {f : FoldClaim k.lane.types}
    (rd : readFold z bytes = some ⟨k,f⟩) : k.seed = z := by
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at rd
  obtain ⟨s,_,c,_,g,_,out⟩ := rd
  split at out
  · contradiction
  · exact (congrArg (fun v => v.1.seed) (Option.some.inj out)).symm

private theorem returned (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (p : Equiv.Perm Block)
    (allowance : ℕ) (read : readFold k.seed bytes = some ⟨k,g⟩)
    (pass : (CheckpointOriginalFoldTrace.inspect k.seed bytes allowance).run p = true) :
    ReturnsOpening k g g.witness allowance (CheckpointOriginalChallenge.site k g p) bytes p := by
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,found,f,has,eq⟩ := read
  split at eq
  · contradiction
  next =>
    cases Option.some.inj eq
    exact ⟨pass,s,c,f,dec,found,has,rfl,rfl,rfl,rfl,rfl⟩

private theorem full_returned (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (p : Equiv.Perm Block)
    (allowance total : ℕ) (read : readFold k.seed bytes = some ⟨k,g⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true) :
    ReturnsOpening k g g.witness allowance (CheckpointOriginalChallenge.site k g p) bytes p := by
  apply returned k g bytes p allowance read
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,found,f,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    exact ((CheckpointOriginalVerifier.positive_replay k.seed bytes s allowance total c f p dec found has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2

noncomputable def selectInput (k : KeyInput) (f : FoldClaim k.lane.types) : Kind14RetryProgram.Program Block := do
  let pp ← Kind14RetryProgram.keyWords k
  let acc ← digest f.running
  (fun out => out.1.block) <$> RoK.Duplex.run (r := 12) (Duplex.rootOf (tag k.app (List.ofFn k.seed)))
    ((statement k f pp acc).map Duplex.opOf)

theorem select_value (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (selectInput k f).run p = (initialState k f p).block := by
  simp only [selectInput,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,
    initialState,statementOps,Duplex.run_eq]

theorem select_length (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    ((selectInput k f).trace p).length ≤ (OracleComp.runLog (answers p) (CheckpointSetupFold.compute k f)).length := by
  apply le_trans _ (CheckpointComputeTrace.final_trace_length k f p)
  simp only [selectInput,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map,List.length_append]
  rw [Nat.add_assoc]
  apply Nat.add_le_add_left
  apply Nat.add_le_add_left
  simp only [foldTrace]
  simp only [List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace,List.length_append]
  exact Nat.le_add_right _ _

noncomputable def select (z : Seed) (bs : List Bool) (allowance : ℕ) : Kind14RetryProgram.Program (Option Block) :=
  match readFold z bs with
  | none => .pure none
  | some ⟨k,f⟩ => CheckpointPairFuel.cutoff allowance (some <$> selectInput k f)

theorem select_calls (z : Seed) (bs : List Bool) (allowance : ℕ) :
    (select z bs allowance).QueryBound allowance := by
  unfold select
  split
  · exact .pure _ _
  · exact CheckpointPairFuel.cutoff_bound ..

theorem selected (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (p : Equiv.Perm Block)
    (allowance total : ℕ) (read : readFold k.seed bytes = some ⟨k,g⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true) :
    (select k.seed bytes allowance).run p = some (initialState k g p).block := by
  rw [select,read,CheckpointPairFuel.cutoff_value,RoK.OracleComp.run_map,select_value]
  rw [RoK.OracleComp.trace_map]
  apply (select_length k g p).trans
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,parsed,r,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    cases Option.some.inj eq
    have fold := ((CheckpointOriginalVerifier.positive_replay _ bytes s allowance total c r p dec parsed has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2
    obtain ⟨_,_,_,fits⟩ := CheckpointOriginalChallenge.verified _ bytes s c r dec parsed has p allowance fold
    exact fits

open RoK SelectedCheckpoint PermQuery in
noncomputable def locate (z : Seed) (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History) (allowance : ℕ) :
    Program Block (Result Block (List Bool)) := do
  let bytes ← A
  let site ← (select z bytes allowance).mapQuery Sum.inl
  match site with
  | none => return .absent
  | some x => inspect x A h

open RoK SelectedCheckpoint PermQuery in
theorem locate_value (k : KeyInput) (f : FoldClaim k.lane.types) (A : CheckpointOriginalFoldTrace.Producer)
    (h : CheckpointInitialWalk.History) (p : Equiv.Perm Block) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true) :
    (CheckpointOriginalInitial.locate k.seed A h allowance).run (answer p) = (inspect (initialState k f p).block A h).run (answer p) := by
  simp only [CheckpointOriginalInitial.locate,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.run_mapQuery]
  have chosen : (select k.seed (A.run (answer p)) allowance).run ((answer p) ∘ Sum.inl) = some (initialState k f p).block :=
    selected k f _ p allowance total read pass
  rw [chosen]

open RoK SelectedCheckpoint PermQuery in
theorem locate_calls (z : Seed) (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History)
    (queries allowance : ℕ) (bounded : A.QueryBound queries) :
    (CheckpointOriginalInitial.locate z A h allowance).QueryBound (queries + (allowance + queries)) := by
  unfold CheckpointOriginalInitial.locate
  simp only [RoK.OracleComp.bind_eq]
  apply bounded.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bytes _
  apply ((select_calls z bytes allowance).mapQuery Sum.inl).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro site _
  cases site with
  | none => exact .pure _ _
  | some x =>
    change (SelectedCheckpoint.inspect x A h).QueryBound queries
    unfold SelectedCheckpoint.inspect
    split
    · exact .pure _ _
    · exact locate_budget x A h queries bounded

noncomputable def residual (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  let ch := verifierChallenges k g p
  CheckpointRealInitial.residual k.app (List.ofFn k.seed) g ((fun j => (g.witness j).toRq),0) ch.α ch.βlo ch.γ

noncomputable def claimedSum (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  let ch := verifierChallenges k g p
  ch.γ^2 * vAccLC k.lane.idx ch.βlo (laneToLinC k.lane.idx k.lane.bits g.running).c0

noncomputable def candidateTarget (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  let ch := verifierChallenges k g p
  CheckpointTrueRound.lane k.app (List.ofFn k.seed) g (fun j => (g.witness j).toRq) 0 ch.α ch.βlo ch.γ

def ReadingMismatch (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Prop :=
  (∃ i : Fin 5, g.proof.v1 i.castSucc ≠ candidateReadings k g p 1 0 i.castSucc) ∨
    g.proof.v0 (Fin.last 5) ≠ candidateReadings k g p g.running.u.toRq (fun j => (g.witness j).toRq) (Fin.last 5)

open Math Protocols OracleComp CheckpointGamma in
def FoldChecks (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Prop :=
    let ch := verifierChallenges k g p
    laneHolds k.lane.idx k.lane.bits k.lane.b k.lane.dk.cs g.fresh.2 g.running ch.α ch.βlo ch.γ ch.ρ ch.lam
      g.proof.msgs g.proof.v1 g.proof.v0 g.proof.Y1 g.proof.Y0 = true

open OracleComp in
theorem fold_of_output (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) {u}
    (out : evalWithAnswerFn (CheckpointPermutation.answers p) (CheckpointSetupFold.compute k g) = some u) :
    FoldChecks k g p := by
  rw [compute_value] at out
  unfold CheckpointTargetFold.result at out
  split at out
  next valid => exact valid.2
  next => contradiction

theorem checked_fold (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (p : Equiv.Perm Block)
    (allowance total : ℕ) (read : readFold k.seed bytes = some ⟨k,g⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true) :
    FoldChecks k g p := by
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,found,f,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    have accepted := ((CheckpointOriginalVerifier.positive_replay z bytes s allowance total c f p dec found has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2
    obtain ⟨u,out,_,_⟩ := CheckpointOriginalChallenge.verified z bytes s c f dec found has p allowance accepted
    cases Option.some.inj eq
    exact fold_of_output _ _ _ out

open Math Protocols OracleComp CheckpointGamma in
theorem checked_readings (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (fold : FoldChecks k g p) :
    let ch := verifierChallenges k g p
    RoK.reducedClaim (claimedSum k g p) (laneRoundPolys k.lane.idx k.lane.bits g.running ch g.proof) ch.ρ ≠
      MvPolynomial.eval ch.ρ (candidateTarget k g p) → ReadingMismatch k g p := by
  intro ch different
  have eqn := fold
  unfold FoldChecks at eqn
  simp only [laneHolds,Bool.and_eq_true,decide_eq_true_eq] at eqn
  have final := eqn.1.1
  by_contra no
  obtain ⟨fresh,running⟩ := not_or.mp no
  have agree := fun i => Classical.not_not.mp (fun h => fresh ⟨i,h⟩)
  have eqRunning := Classical.not_not.mp running
  rw [laneFinalVC_eq,funext agree,eqRunning] at final
  apply different
  exact (reducedClaim_roundPolys g.proof.msgs ch.ρ (claimedSum k g p)).trans (final.trans
    (eval_laneQ (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) k.lane.idx Fq2.basis
      (negaRingTwist Params.v1Modulus 64) (binEquiv 19) (k.lane.lay.span.toLayout Params.v1Modulus)
      (by decide : 64 ≤ 64) 2 k.lane.dk.cs.toSpec k.lane.dk.cs.pubSet (k.lane.dk.cs.pubVals g.fresh.2)
      (toRqLin (laneToLinC k.lane.idx k.lane.bits g.running)) ch.α ch.βlo ch.γ ch.ρ _ _))

open Math Protocols CheckpointGamma in
noncomputable def candidateRow (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) (fresh : Bool) (i : Fin 2) :=
  let X := k.lane
  let ch := verifierChallenges k g p
  let C := laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis
    (toRqLin (laneToLinC X.idx X.bits g.running)) ch.βlo ch.ρ
  laneStackRow Fq2.basis (negaRingTwist Params.v1Modulus 64) (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus)
    (X.dk.cs.toSpec.priv X.dk.cs.pubSet) ch.ρ (stackCf X.bits C ch.lam) i (if fresh then 1 else g.running.u.toRq)
    (fun j => (if fresh then g.proof.Y1 j else g.proof.Y0 j).toRq)
    (if fresh then 0 else fun j => (g.witness j).toRq)

def ProjectionFailure (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Prop :=
  ∃ fresh : Bool,
    let claimed := if fresh then g.proof.v1 else g.proof.v0
    let actual := sideReadings k g p fresh
    claimed ≠ actual ∧
      (MvPolynomial.eval (CheckpointLambdaUniform.triples (p (stackingState k g p).block)) (CheckpointLambdaPoly.polynomial k.app (List.ofFn k.seed) claimed actual) = 0 ∨
       ∃ i, candidateRow k g p fresh i ≠ 0)

open Math Protocols CheckpointGamma CheckpointValueMix in
theorem checked_side_mix (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (fold : FoldChecks k g p) (side : Bool)
    (zero : ∀ i, candidateRow k g p side i = 0) :
    let lam := (verifierChallenges k g p).lam
    mix k.app (List.ofFn k.seed) lam (if side then g.proof.v1 else g.proof.v0) =
      mix k.app (List.ofFn k.seed) lam (sideReadings k g p side) := by
  let X := k.lane
  let ch := verifierChallenges k g p
  let C := laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis
    (toRqLin (laneToLinC X.idx X.bits g.running)) ch.βlo ch.ρ
  have rows := ctR_of_laneStackRows (negaCoeffRep Params.v1Modulus 64) Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) X.bits (X.dk.cs.toSpec.priv X.dk.cs.pubSet) ch.ρ C ch.lam
  have ok := fold
  unfold FoldChecks at ok
  simp only [laneHolds,Bool.and_eq_true,decide_eq_true_eq] at ok
  cases side
  · exact ok.2.symm.trans ((ctRC_eq _).trans (rows _ _ _ zero))
  · exact ok.1.2.symm.trans ((ctRC_eq _).trans (rows 1 _ 0 zero))

open Math Protocols CheckpointGamma in
theorem checked_projection (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (fold : FoldChecks k g p)
    (wrong : ReadingMismatch k g p) : ProjectionFailure k g p := by
  rcases wrong with ⟨j,ne⟩ | ne
  · refine ⟨true,fun eq => ne (congrFun eq _),?_⟩
    by_cases h : ∃ i, candidateRow k g p true i ≠ 0
    · exact .inr h
    push Not at h
    left
    rw [← stacking_reply,CheckpointLambdaPoly.eval_eq,sub_eq_zero]
    exact checked_side_mix k g p fold true h
  · refine ⟨false,fun eq => ne (congrFun eq _),?_⟩
    by_cases h : ∃ i, candidateRow k g p false i ≠ 0
    · exact .inr h
    push Not at h
    left
    rw [← stacking_reply,CheckpointLambdaPoly.eval_eq,sub_eq_zero]
    exact checked_side_mix k g p fold false h

def CorrectStart (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Prop :=
  claimedSum k g p = RoK.cubeSum (candidateTarget k g p)

open RoK in
def RoundDiscrepancy (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Prop :=
  let ch := verifierChallenges k g p
  let msgs := laneRoundPolys k.lane.idx k.lane.bits g.running ch g.proof
  let target := candidateTarget k g p
  let honestMsgs := (honest target).msgs ch.ρ
  let diff := fun j => msgs j - honestMsgs j
  msgs 0 ≠ honestMsgs 0 ∧
    ((∃ j, diff j ≠ 0 ∧ (diff j).natDegree ≤ 8 ∧ (diff j).eval (ch.ρ j) = 0) ∨
      (reducedClaim (claimedSum k g p) msgs ch.ρ ≠ MvPolynomial.eval ch.ρ target ∧ ReadingMismatch k g p ∧ ProjectionFailure k g p))

open RoK in
theorem rounds (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) (bytes : List Bool) (allowance total : ℕ)
    (read : readFold k.seed bytes = some ⟨k,g⟩) (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true)
    (bad : ¬ CorrectStart k g p) :
    RoundDiscrepancy k g p := by
  unfold RoundDiscrepancy
  intro ch msgs target honestMsgs diff
  have reported : RoundChecks 8 (claimedSum k g p) msgs ch.ρ := by
    apply roundChecksAt_roundPolys (D := fun _ => 8)
    intro i
    exact ⟨CheckpointRoundRoots.message_length k.app _ g i,by decide⟩
  obtain ⟨honestChecks,final⟩ := sumcheck_complete (Q := target)
    (CheckpointTrueRound.lane_degree k.app _ g (fun j => (g.witness j).toRq) 0 ch.α ch.βlo ch.γ) ch.ρ
  refine ⟨fun eq => bad ((roundChecks_succ.mp reported).2.1.symm.trans
    (eq ▸ (roundChecks_succ.mp honestChecks).2.1)),?_⟩
  by_cases same : reducedClaim (claimedSum k g p) msgs ch.ρ = MvPolynomial.eval ch.ρ target
  · obtain ⟨j,ne,root⟩ := CheckpointTrueRound.crossing reported honestChecks bad (same.trans final.symm)
    exact .inl ⟨j,sub_ne_zero.mpr ne,(Polynomial.natDegree_sub_le ..).trans
      (max_le (reported j).1 (honestChecks j).1),by rw [Polynomial.eval_sub,root,sub_self]⟩
  · have fold := checked_fold k g bytes p allowance total read pass
    have wrong := checked_readings k g p fold same
    exact .inr ⟨same,wrong,checked_projection k g p fold wrong⟩

theorem correct_iff (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    CorrectStart k g p ↔ residual k g p = 0 :=
  CheckpointPairValidity.cube_sum_at_challenges k.app _ g ((fun j => (g.witness j).toRq),0) _ _ _

def Matches (k : KeyInput) (f g : FoldClaim k.lane.types) (bytes : List Bool)
    (allowance total : ℕ) (x : Block) (p : Equiv.Perm Block) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true ∧
    fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f ∧ (initialState k g p).block = x

def Report (k : KeyInput) (W V : k.lane.types.RunningWitness) : Prop :=
  keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed) (seedBits (RqC.encodeVec (fun j => W j - V j)))

def Hidden (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (bytes : List Bool) (allowance total : ℕ) (x : Block) (p : Equiv.Perm Block) : Prop :=
  ∃ g, Matches k f g bytes allowance total x p ∧ CorrectStart k g p ∧ ¬ Report k W g.witness

def Advances (k : KeyInput) (f : FoldClaim k.lane.types) (bytes : List Bool) (allowance total : ℕ) (x : Block)
    (p : Equiv.Perm Block) : Prop :=
  ∃ g, Matches k f g bytes allowance total x p ∧ (Report k f.witness g.witness ∨ RoundDiscrepancy k g p)

attribute [local irreducible] CheckpointPairValidity.evaluated CheckpointPairValidity.freshRange
  CheckpointRealInitial.residual
  CheckpointOriginalFoldTrace.inspect readFold verifierChallenges residual initialState

private theorem same_residual (k : KeyInput) (g f : FoldClaim k.lane.types) (uv : WitnessPair)
    (α : Fin 25 → Fq2 Modulus 2) (β : Fin 6 → Fq2 Modulus 2) (γ : Fq2 Modulus 2)
    (run : g.running = f.running) (pub : g.fresh.2 = f.fresh.2) :
    CheckpointRealInitial.residual k.app (List.ofFn k.seed) g uv α β γ =
      CheckpointRealInitial.residual k.app (List.ofFn k.seed) f uv α β γ := by
  have hr : CheckpointPairValidity.running k.app (List.ofFn k.seed) g uv =
      CheckpointPairValidity.running k.app (List.ofFn k.seed) f uv :=
    by unfold CheckpointPairValidity.running; rw [run]
  have hc : CheckpointPairValidity.freshCCS k.app (List.ofFn k.seed) g uv =
      CheckpointPairValidity.freshCCS k.app (List.ofFn k.seed) f uv :=
    by unfold CheckpointPairValidity.freshCCS; rw [pub]
  unfold CheckpointRealInitial.residual
  rw [hr,hc]

theorem matching_return (k : KeyInput) (f g : FoldClaim k.lane.types)
    (bytes : List Bool) (allowance total : ℕ) (p : Equiv.Perm Block)
    (read : readFold k.seed bytes = some ⟨k,g⟩) (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true)
    (st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f) :
    ReturnsOpening k f g.witness allowance (CheckpointOriginalChallenge.site k g p) bytes p := by
  have run : g.running = f.running := by simpa only [fileStatement] using congrArg (fun s => s.acc) st
  have fresh : g.fresh.1 = f.fresh.1 := by simpa only [fileStatement] using congrArg (fun s => s.fresh) st
  obtain ⟨ok,s,c,r,dec,parsed,proof,app,cm,fr,w,whereAt⟩ := full_returned k g bytes p allowance total read pass
  exact ⟨ok,s,c,r,dec,parsed,proof,app,cm.trans (congrArg _ run),fr.trans fresh,w,whereAt⟩

theorem matching_witness (k : KeyInput) (f g : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (zero : f.fresh.1 = 0) (a : ℕ) (y : Block) (orig : List Bool) (o : Equiv.Perm Block)
    (anchor : ReturnsOpening k f W a y orig o) (bytes : List Bool) (allowance total : ℕ) (p : Equiv.Perm Block)
    (read : readFold k.seed bytes = some ⟨k,g⟩) (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true)
    (st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f) :
    W = g.witness ∨ Report k W g.witness := by
  have other := matching_return k f g bytes allowance total p read pass st
  exact zero_fresh_return k f W g.witness a allowance y _ orig bytes o p zero anchor other

theorem initial_score_of_match (k : KeyInput) (f g : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (x : Block) (p : Equiv.Perm Block) (start : CorrectStart k g p) (saved : W = g.witness)
    (st : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (atX : (initialState k g p).block = x) :
    initialScore k f ((fun j => (W j).toRq),0) (rates p x) = 1 := by
  have eq := (correct_iff k g p).mp start
  have run : g.running = f.running := by simpa only [fileStatement] using congrArg (fun s => s.acc) st
  have pub : g.fresh.2 = f.fresh.2 := by simpa only [fileStatement] using congrArg (fun s => s.state) st
  obtain ⟨alpha,beta,gamma⟩ := challenges k g p
  rw [atX] at alpha beta gamma
  simp only [residual] at eq
  rw [alpha,beta,gamma,←saved] at eq
  unfold initialScore
  apply ite_eq_left
  exact (same_residual k g f _ _ _ _ run pub).symm.trans eq


theorem hidden_rate (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (zero : f.fresh.1 = 0) (a : ℕ) (y : Block) (orig : List Bool) (o : Equiv.Perm Block)
    (anchor : ReturnsOpening k f W a y orig o) (h : CheckpointInitialWalk.History) (x : Block)
    (ref : CheckpointInitialAverage.Worlds h) (fresh : x ∉ h.map Prod.fst) (room : h.length + 6 ≤ Modulus^12)
    (A : CheckpointOriginalFoldTrace.Producer) (allowance total : ℕ) :
    (𝔼 p : CheckpointInitialAverage.Worlds h,
      if Hidden k f W (A.run (RoK.PermQuery.answer p.val)) allowance total x p.val then (1:ℝ) else 0) ≤
      27/(Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss h.length := by
  apply le_trans _ (adaptive_physical_rate k f (fun _ _ => f) (fun _ _ j => (W j).toRq) (fun _ _ => rfl) h x ref fresh room)
  apply Finset.expect_le_expect
  intro p _
  split
  next hit =>
    obtain ⟨g,⟨read,pass,st,atX⟩,start,noReport⟩ := hit
    have saved := (matching_witness k f g W zero a y orig o anchor _ allowance total p.val read pass st).resolve_right noReport
    exact (initial_score_of_match k f g W x p.val start saved st atX).ge
  next => simp only [initialScore]; split <;> norm_num

open RoK SelectedCheckpoint PermQuery in
theorem original_retry (k : KeyInput) (f : FoldClaim k.lane.types) (zero : f.fresh.1 = 0)
    (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History)
    (p : CheckpointInitialAverage.Worlds h) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : Site Block (List Bool)) (found : (inspect (initialState k f p.val).block A h).run (answer p.val) = .found cp)
    (room : cp.before.length + 6 ≤ Modulus^12) :
    let x := (initialState k f p.val).block
    (∀ q : CheckpointInitialAverage.Worlds cp.before, A.run (answer q.val) = (cp.next (q.val x)).run (answer q.val)) ∧
    (𝔼 q : CheckpointInitialAverage.Worlds cp.before,
      if Hidden k f f.witness ((cp.next (q.val x)).run (answer q.val)) allowance total x q.val then (1:ℝ) else 0) ≤
      27/(Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length := by
  intro x
  unfold SelectedCheckpoint.inspect at found
  split at found
  · simp only [RoK.OracleComp.run_pure'] at found
    contradiction
  next fresh =>
    obtain ⟨agrees,unused,replay⟩ := located x A h p.val p.property fresh cp found
    have same (q : CheckpointInitialAverage.Worlds cp.before) := (replay q.val q.property).1
    refine ⟨same,?_⟩
    simp_rw [←same]
    exact hidden_rate k f f.witness zero allowance _ _ p.val (full_returned k f _ p.val allowance total read pass)
      cp.before x ⟨p.val,agrees⟩ unused room A allowance total

open RoK SelectedCheckpoint PermQuery in
theorem original_evidence (k : KeyInput) (f : FoldClaim k.lane.types) (zero : f.fresh.1 = 0)
    (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History)
    (p : CheckpointInitialAverage.Worlds h) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : Site Block (List Bool)) (found : (CheckpointOriginalInitial.locate k.seed A h allowance).run (answer p.val) = .found cp)
    (room : cp.before.length + 6 ≤ Modulus^12) (evidence : FoldClaim k.lane.types → Equiv.Perm Block → Prop)
    (certify : ∀ g (v : Equiv.Perm Block) bytes, readFold k.seed bytes = some ⟨k,g⟩ →
      (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run v = true →
      f.witness = g.witness → ¬ CorrectStart k g v → evidence g v) :
    let x := (initialState k f p.val).block
    (∀ q : CheckpointInitialAverage.Worlds cp.before, A.run (answer q.val) = (cp.next (q.val x)).run (answer q.val)) ∧
    let bytes := fun q : CheckpointInitialAverage.Worlds cp.before => (cp.next (q.val x)).run (answer q.val)
    (𝔼 q, if (∃ g, Matches k f g (bytes q) allowance total x q.val ∧ (Report k f.witness g.witness ∨ evidence g q.val)) then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, Matches k f g (bytes q) allowance total x q.val then (0:ℝ) else 1) +
        (27/(Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length) := by
  intro x
  rw [locate_value k f A h p.val allowance total read pass] at found
  obtain ⟨same,rate⟩ := original_retry k f zero A h p allowance total read pass cp found room
  refine ⟨same,?_⟩
  intro bytes
  apply le_trans _ (add_le_add_right rate _)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro q _
  by_cases ok : (∃ g, Matches k f g (bytes q) allowance total x q.val ∧ (Report k f.witness g.witness ∨ evidence g q.val))
  · rw [ite_eq_left ok]; split_ifs <;> norm_num
  · rw [ite_eq_right ok]
    split
    next hit =>
      obtain ⟨g,matchG⟩ := hit
      have no := fun (e : Report k f.witness g.witness ∨ evidence g q.val) => ok ⟨g,matchG,e⟩
      have anchor := full_returned k f _ p.val allowance total read pass
      have saved := (matching_witness k f g f.witness zero allowance _ _ p.val anchor _ allowance total q.val
        matchG.1 matchG.2.1 matchG.2.2.1).resolve_right (fun report => no (.inl report))
      have hide : Hidden k f f.witness (bytes q) allowance total x q.val :=
        ⟨g,matchG,Classical.byContradiction (fun bad => no (.inr (certify g q.val (bytes q) matchG.1 matchG.2.1 saved bad))),fun report => no (.inl report)⟩
      change 1 ≤ 0 + (if Hidden k f f.witness (bytes q) allowance total x q.val then 1 else 0)
      rw [ite_eq_left hide]; norm_num
    next => split_ifs <;> norm_num

open RoK SelectedCheckpoint PermQuery in
theorem original_outcome (k : KeyInput) (f : FoldClaim k.lane.types) (zero : f.fresh.1 = 0)
    (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History)
    (p : CheckpointInitialAverage.Worlds h) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : Site Block (List Bool)) (found : (CheckpointOriginalInitial.locate k.seed A h allowance).run (answer p.val) = .found cp)
    (room : cp.before.length + 6 ≤ Modulus^12) :
    let x := (initialState k f p.val).block
    (∀ q : CheckpointInitialAverage.Worlds cp.before, A.run (answer q.val) = (cp.next (q.val x)).run (answer q.val)) ∧
    let bytes := fun q : CheckpointInitialAverage.Worlds cp.before => (cp.next (q.val x)).run (answer q.val)
    (𝔼 q, if Advances k f (bytes q) allowance total x q.val then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, Matches k f g (bytes q) allowance total x q.val then (0:ℝ) else 1) +
        (27/(Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length) :=
  original_evidence k f zero A h p allowance total read pass cp found room (RoundDiscrepancy k)
    (fun g v bytes decoded verified _ => rounds k g v bytes allowance total decoded verified)

end ProtogaLattice.Exec.IVC.CheckpointOriginalInitial
