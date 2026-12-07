import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Coverage
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Round

/-! # Locating a failed projected predecessor equation in the file's sumcheck -/

namespace ProtogaLattice.Exec.IVC.CheckpointScanResidual
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointEndRead CheckpointBlockLeaf CheckpointRoundCausal CheckpointRealRound CheckpointTrueRound CheckpointBlockChosen
  CheckpointPredecessor CheckpointPairValidity CheckpointRepeatedOpening CheckpointGamma
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput) (f : File k.app (List.ofFn k.seed)) (uv : HistoryFoldCollision.WitnessPair) (p : World)
local notation "seed" => List.ofFn k.seed
local notation "H" => leafOracle k.app seed p
local notation "c" => ch k.app seed H f

def finalEquation : Prop :=
  roundClaim f.proof.msgs (c).ρ (start k.app seed H f) 25 le_rfl =
    laneFinalVC 2 (k.app.lane seed).dk.cs f.fresh.2 (c).α (c).γ (c).ρ
      (fun i => f.proof.v1 i.castSucc) (f.proof.v0 (Fin.last 5))

open CheckpointValueMix in
def ParentChecks : Prop :=
  finalEquation k f p ∧
    ctRC f.proof.Y1 = mix k.app seed (c).lam f.proof.v1 ∧
    ctRC f.proof.Y0 = mix k.app seed (c).lam f.proof.v0

open CheckpointPrefixProjection CheckpointPrefixRow in
theorem parent_checks (f : FoldClaim k.lane.types) (w : k.lane.types.FreshWitness)
    (opened : (k.app.relation seed).fresh f.fresh w) :
    let io := (k.app.relation seed).read w
    io.1.key = k.lane.scheme.key → 0 < io.1.iteration →
      ParentChecks k (embeddedFile k io.1) CheckpointDeployedWorld.world := by
  intro io key pos
  have step := (ReachableTerminal.circuit k.app seed f.fresh w opened).1
  change k.lane.scheme.Transition io.1 io.2 at step
  obtain ⟨zero,_,_⟩ | ⟨_,_,verify⟩ := step.2.2.2
  · exact (pos.ne' zero).elim
  have holds := ((k.lane.scheme_verify_eq_some_iff_holds (by decide) ..).mp verify).2.1
  simp only [laneHolds,Bool.and_eq_true,decide_eq_true_eq] at holds
  have st : fileStatement k.app seed (embeddedFile k io.1) = transcript k io.1 := by
    simp only [transcript,fileStatement,embeddedFile,key]
  have choices : ch k.app seed (leafOracle k.app seed CheckpointDeployedWorld.world) (embeddedFile k io.1) =
      laneChallenges k.lane.xof (transcript k io.1) io.1.proof := by
    simp only [ch,st,CheckpointDeployedWorld.oracle,laneChallenges,LaneReplyFork.withOracle_reads]
    rfl
  unfold ParentChecks finalEquation start
  rw [choices]
  exact ⟨holds.1.1,holds.1.2,holds.2⟩

open CheckpointLambdaPoly in
def Failure : Prop :=
    ¬finalEquation k f p ∨
    (∃ i : Fin 5, f.proof.v1 i.castSucc ≠ readings k.app seed H f 1 uv.2 i.castSucc) ∨
    f.proof.v0 (Fin.last 5) ≠ readings k.app seed H f (RqC.toRq f.running.u) uv.1 (Fin.last 5) ∨
    ∃ j : Fin 25, Crosses k.app seed H f uv j ∧ (discrepancy k.app seed H f uv j).natDegree ≤ 8

open CheckpointLambdaPoly in
theorem obstruction (failed : passes k f uv p ≠ 1) : Failure k f uv p := by
  classical
  by_cases eqn : finalEquation k f p
  swap
  · exact Or.inl eqn
  right
  by_cases fresh : ∀ i : Fin 5, f.proof.v1 i.castSucc = readings k.app seed H f 1 uv.2 i.castSucc
  swap
  · exact Or.inl (Classical.not_forall.mp fresh)
  right
  by_cases running : f.proof.v0 (Fin.last 5) = readings k.app seed H f (RqC.toRq f.running.u) uv.1 (Fin.last 5)
  swap
  · exact Or.inl running
  right
  let X := k.app.lane seed
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  have evals := eval_laneQ (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) (by decide : 64 ≤ 64) 2 X.dk.cs.toSpec X.dk.cs.pubSet
    (X.dk.cs.pubVals f.fresh.2) L (c).α (c).βlo (c).γ (c).ρ uv.1 uv.2
  unfold finalEquation at eqn
  rw [laneFinalVC_eq,funext fresh,running] at eqn
  have last := (reducedClaim_roundPolys f.proof.msgs (c).ρ (start k.app seed H f)).trans (eqn.trans evals)
  have wrong : start k.app seed H f ≠ cubeSum (recoveredTarget k.app seed H f uv) := by
    intro same
    have zero := (cube_sum_residual k.app seed H f uv).mp same
    exact failed (ite_eq_left zero)
  have truth := sumcheck_complete (Q := recoveredTarget k.app seed H f uv) (lane_degree k.app seed f uv.1 uv.2 _ _ _) (c).ρ
  obtain ⟨j,ne,root⟩ := crossing (checks k.app seed H f) truth.1 wrong (last.trans truth.2.symm)
  exact ⟨j,⟨sub_ne_zero.mpr ne,by simpa only [CheckpointRealRound.discrepancy,Polynomial.eval_sub,sub_eq_zero] using root⟩,round_degree ..⟩

open CheckpointLambdaPoly CheckpointValueMix CheckpointJointSum in
theorem reading_projection (b : Bool)
    (advertised : ctRC (if b then f.proof.Y1 else f.proof.Y0) = mix k.app seed (c).lam (claim k.app seed f b))
    (zero : witnessRow k.app seed H f (if b then uv.2 else uv.1) b = 0) :
    mix k.app seed (c).lam (claim k.app seed f b) = mix k.app seed (c).lam (actual k.app seed H f uv b) := by
  let X := k.app.lane seed
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  let C := laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis L (c).βlo (c).ρ
  have exactRow := ctR_of_laneStackRows (negaCoeffRep Params.v1Modulus 64) Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) X.bits (X.dk.cs.toSpec.priv X.dk.cs.pubSet) (c).ρ C (c).lam
  rw [←advertised]
  cases b
  · exact (ctRC_eq _).trans (exactRow _ _ uv.1 (congrFun zero))
  · exact (ctRC_eq _).trans (exactRow 1 _ uv.2 (congrFun zero))

open CheckpointLambdaPoly CheckpointValueMix CheckpointJointSum in
theorem parent_projection (checked : ParentChecks k f p) (b : Bool)
    (zero : witnessRow k.app seed H f (if b then uv.2 else uv.1) b = 0) :
    mix k.app seed (c).lam (claim k.app seed f b) = mix k.app seed (c).lam (actual k.app seed H f uv b) := by
  have advertised : ctRC (if b then f.proof.Y1 else f.proof.Y0) = mix k.app seed (c).lam (claim k.app seed f b) := by
    cases b
    · exact checked.2.2
    · exact checked.2.1
  exact reading_projection k f uv p b advertised zero

open CheckpointLambdaPoly CheckpointValueMix CheckpointJointSum in
theorem parent_residual (checked : ParentChecks k f p) (failed : passes k f uv p ≠ 1) :
    (∃ b : Bool, let v := claim k.app seed f b
                 let w := actual k.app seed H f uv b
                 let d := CheckpointLambdaPoly.polynomial k.app seed v w
                 v ≠ w ∧ d ≠ 0 ∧ d.totalDegree ≤ 3 ∧
                   (MvPolynomial.eval (c).lam d = 0 ∨
                     witnessRow k.app seed H f (if b then uv.2 else uv.1) b ≠ 0)) ∨
    ∃ j : Fin 25, Crosses k.app seed H f uv j ∧ (discrepancy k.app seed H f uv j).natDegree ≤ 8 := by
  have reading (b : Bool) :
      let w := actual k.app seed H f uv b
      let d := CheckpointLambdaPoly.polynomial k.app seed (claim k.app seed f b) w
      MvPolynomial.eval (c).lam d = 0 ∨
        witnessRow k.app seed H f (if b then uv.2 else uv.1) b ≠ 0 := by
    intro w d
    rw [show MvPolynomial.eval (c).lam d = _ from eval_eq k.app seed _ _ _,sub_eq_zero]
    by_cases zero : witnessRow k.app seed H f (if b then uv.2 else uv.1) b = 0
    · exact .inl (parent_projection k f uv p checked b zero)
    · exact .inr zero
  rcases obstruction k f uv p failed with bad | ⟨i,ne⟩ | ne | cross
  · exact (bad checked.1).elim
  · have wrong : claim k.app seed f true ≠ actual k.app seed H f uv true := fun eq => ne (congrFun eq i.castSucc)
    exact .inl ⟨true,wrong,polynomial_ne k.app seed _ _ wrong,degree k.app seed _ _,reading true⟩
  · have wrong : claim k.app seed f false ≠ actual k.app seed H f uv false := fun eq => ne (congrFun eq (Fin.last 5))
    exact .inl ⟨false,wrong,polynomial_ne k.app seed _ _ wrong,degree k.app seed _ _,reading false⟩
  · exact .inr cross

section
open CheckpointPermutation CheckpointHistoryReplay HistoryChainSoundness CheckpointSavedPair CheckpointFailedPrediction
  CheckpointPrefixProjection CheckpointLambdaPoly OracleSpec
local notation "pinned" => CheckpointDeployedWorld.world
variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
variable (bits : CheckpointCheckedSeeded.Coins limits tries)
local notation "root" => CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned

theorem reached_checks (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (failure : originalFailure k B limits caps tries bits) :
    ∃ r, (raw k (producer k B limits caps tries bits)).run pinned = some r ∧ ParentChecks k r.1 pinned := by
  obtain ⟨x,y,hit,gate⟩ := failure
  obtain ⟨f,W,w,src,saved,checked⟩ := reached_checked k B limits caps tries bits x y inv depth hit
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit).1
  change (frame k B limits caps tries bits).1.2 = _ at ended
  have bad : failed k x y (f,W,w) := by
    by_contra no
    simp only [CheckpointFailedPrediction.report,ended,saved,ite_eq_right no,Option.isSome_none,Bool.false_eq_true] at gate
  have key := bad.1.1
  rw [src.2.2.2.2.2.2.2.2.1] at key
  exact ⟨_,(checked bad).1,parent_checks k f w src.2.2.2.2.2.2.2.1.2 (key.symm.trans src.2.2.1) bad.2.1⟩
end

open CheckpointPairProgram CheckpointPairCertificate CheckpointNestedBlock OracleSpec in
theorem scan_failure (A : OracleComp CheckpointPermutation.Mixed (Option (Submission k.app seed)))
    (slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n) (u : Reading k.app seed)
    (got : (CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p = some u)
    (miss : CheckpointRepeatedCoverage.scanCovered k A f slack n cap bits p = false) :
    let a := first k.app seed u
    let b := second k.app seed u
    Bounded k.app seed f a → Bounded k.app seed f b → a.1 ≠ b.1 →
      Failure k f (candidate a b) p := by
  intro a b bl bv ne
  apply obstruction
  intro pass
  have covered : CheckpointRepeatedCoverage.scanCovered k A f slack n cap bits p = true := by
    simp only [CheckpointRepeatedCoverage.scanCovered,got,Option.any_some,decide_eq_true_eq]
    exact ⟨bl,bv,ne,pass⟩
  simp [miss] at covered

section
open CheckpointPermutation CheckpointFullOutput CheckpointBlockExposure HistoryAdaptiveFork.ChosenFile.Retry
  OracleSpec OracleComp CheckpointLambdaBlock CheckpointLambdaPoly CheckpointValueMix
open scoped BigOperators Classical
open CheckpointKernelCheck CheckpointPairCertificate in
theorem replay_readings (A : OracleComp Mixed (Option (Submission k.app seed))) (q : Equiv.Perm Block)
    (r t : Submission k.app seed) (s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)))
    (one : (CheckpointSavedPair.raw k A).run p = some r) (two : (CheckpointSavedPair.raw k A).run q = some t)
    (cp : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (cq : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) q)
    (short : r.1.folds < 64) (short' : t.1.folds < 64)
    (site : (RoK.SelectedCheckpoint.inspect (rawInput k.app seed r.1 p)
      (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : Agrees q s.before) (same : rawInput k.app seed r.1 p = rawInput k.app seed t.1 q)
    (l v x y : Leaf) (bl : Bounded k.app seed r.1 l) (bv : Bounded k.app seed r.1 v)
    (bx : Bounded k.app seed t.1 x) (by' : Bounded k.app seed t.1 y)
    (ne : l.1 ≠ v.1) (distinct : x.1 ≠ y.1) :
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = true ∨
    kernel k.app seed (difference l v x) = true ∨ kernel k.app seed (difference l v y) = true ∨
    (fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∧ candidate l v = candidate x y ∧
      ∀ b, claim k.app seed r.1 b = claim k.app seed t.1 b ∧
        actual k.app seed H r.1 (candidate l v) b = actual k.app seed (leafOracle k.app seed q) t.1 (candidate x y) b) := by
  obtain ⟨_,v1,v0,beta,rho,st | collision⟩ := returned_matching k.app seed A p q r t s
    ((CheckpointSavedPair.raw_value k A p).symm.trans one) ((CheckpointSavedPair.raw_value k A q).symm.trans two)
    cp cq short short' site agree same
  · have run := congrArg (fun z => z.acc) st
    have matchCm : Matches k.app seed r.1 t.1 := ⟨congrArg (fun z => z.cm) run,congrArg (fun z => z.fresh) st⟩
    rcases CheckpointPairComparison.bounded_pairs k.app seed r.1 l v x y bl bv (transport k.app seed matchCm bx)
      (transport k.app seed matchCm by') ne distinct with eq | left | right
    · refine .inr (.inr (.inr ⟨st,eq.symm,fun b => ?_⟩))
      change r.1.running = t.1.running at run
      exact ⟨by simp only [claim,v1,v0],by simp only [actual,readings,run,beta,rho,eq]⟩
    · exact .inr (.inl left)
    · exact .inr (.inr (.inl right))
  · exact .inl (CheckpointReplayMatch.checked_digest k.app seed r.1 t.1 collision)

theorem prefix_reading (b : Bool) (h : Hist Block)
    (old : Agrees p h) (logged : ∀ e ∈ (program k.app seed f).trace p, e ∈ h)
    (fresh : rawInput k.app seed f p ∉ h.map Prod.fst)
    (wrong : claim k.app seed f b ≠ actual k.app seed H f uv b)
    (N : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    let x := rawInput k.app seed f p
    (𝔼 y : Unused h, let G := leafOracle k.app seed (replace p x y.val)
                      let d := CheckpointLambdaPoly.polynomial k.app seed (claim k.app seed f b) (actual k.app seed G f uv b)
                      if MvPolynomial.eval (ch k.app seed G f).lam d = 0 then (1:ℝ) else 0) ≤
      CheckpointLambdaUniform.rootLoss N := by
  intro x
  apply le_trans _ (CheckpointLambdaUniform.unused_root k.app seed _ _ wrong h N size room)
  apply Finset.expect_le_expect
  intro y _
  let q := replace p x y.val
  have agree := replace_agrees (⟨p,old⟩ : Completion h) fresh y
  have logs := fun e he => agree e (logged e he)
  obtain ⟨beta,rho⟩ := fields_of_prefix k.app seed f f p q rfl logs
  let G := leafOracle k.app seed q
  have fixed : actual k.app seed G f uv b = actual k.app seed H f uv b := by
    simp only [actual,readings,←beta,←rho,G]
  have addr : rawInput k.app seed f q = x := congrArg (fun out => out.1.block)
    (CheckpointFinalBlock.replay_trace (program k.app seed f) p q logs).1
  have point := file_challenge k.app seed f q
  rw [addr,show q x = y.val from replace_at ..] at point
  change (ch k.app seed G f).lam = _ at point
  change (if MvPolynomial.eval (ch k.app seed G f).lam
    (CheckpointLambdaPoly.polynomial k.app seed (claim k.app seed f b) (actual k.app seed G f uv b)) = 0 then _ else _) ≤ _
  simp only [eval_eq,sub_eq_zero,point,fixed,le_refl]

theorem returned_reading (b : Bool) (r : Submission k.app seed) (A : OracleComp Mixed (Option (Submission k.app seed)))
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (wrong : claim k.app seed r.1 b ≠ actual k.app seed H r.1 uv b) :
    let x := rawInput k.app seed r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ ∀ N : ℕ, s.before.length ≤ N → N < Params.v1Modulus^16 →
      (𝔼 y : Unused s.before, let G := leafOracle k.app seed (replace p x y.val)
                             let d := CheckpointLambdaPoly.polynomial k.app seed (claim k.app seed r.1 b) (actual k.app seed G r.1 uv b)
                             if MvPolynomial.eval (ch k.app seed G r.1).lam d = 0 then (1:ℝ) else 0) ≤
        CheckpointLambdaUniform.rootLoss N := by
  intro x
  obtain ⟨s,site,old,fresh,logged,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed) (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r
    ((CheckpointSavedPair.raw_value k A p).symm.trans returned) clean
  exact ⟨s,site,old,fresh,fun N size room => prefix_reading k r.1 uv p b s.before old logged fresh wrong N size room⟩

open CheckpointPairRound CheckpointFullRetry in
theorem sampled_reading (b : Bool) (r : Submission k.app seed) (A : OracleComp Mixed (Option (Submission k.app seed)))
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (wrong : claim k.app seed r.1 b ≠ actual k.app seed H r.1 uv b) :
    let x := rawInput k.app seed r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      ∀ (N padding : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
      let q := fun b => replace p x (sampleOutput s.before free padding b).val
      (𝔼 coin, let G := leafOracle k.app seed (q coin)
               if mix k.app seed (ch k.app seed G r.1).lam (claim k.app seed r.1 b) =
                 mix k.app seed (ch k.app seed G r.1).lam (actual k.app seed G r.1 uv b) then (1:ℝ) else 0) ≤
        CheckpointLambdaUniform.rootLoss N + 1/2^padding := by
  intro x
  obtain ⟨s,site,old,fresh,rate⟩ := returned_reading k uv p b r A returned clean wrong
  refine ⟨s,site,old,fresh,fun N padding size room => ?_⟩
  intro free q
  let test := fun y : Unused s.before => let G := leafOracle k.app seed (replace p x y.val)
    if mix k.app seed (ch k.app seed G r.1).lam (claim k.app seed r.1 b) =
      mix k.app seed (ch k.app seed G r.1).lam (actual k.app seed G r.1 uv b) then (1:ℝ) else 0
  change (𝔼 b, test (sampleOutput s.before free padding b)) ≤ _
  rw [Fintype.expect_equiv (samplerBits s.before free padding) (fun b => test (sampleOutput s.before free padding b)) (fun t => test (draw blockCodec s.before free (CheckpointFullTrial.padding s.before padding) t)) (fun _ => rfl)]
  have gap := (abs_le.mp (draw_bias blockCodec s.before free (CheckpointFullTrial.padding s.before padding) test
    (fun _ => by dsimp only [test]; split <;> norm_num) (fun _ => by dsimp only [test]; split <;> norm_num))).2
  have mass : (𝔼 y, test y) ≤ CheckpointLambdaUniform.rootLoss N := by
    simpa only [test,eval_eq,sub_eq_zero] using rate N size room
  linarith [CheckpointFullTrial.bias s.before padding]

open CheckpointKernelCheck in
def ReplayProjection (A : OracleComp Mixed (Option (Submission k.app seed))) (addr : Block)
    (r : Submission k.app seed) (l v : Leaf) (b : Bool) (q : Equiv.Perm Block) : Prop :=
  ∃ (t : Submission k.app seed) (x y : Leaf),
    (CheckpointSavedPair.raw k A).run q = some t ∧ CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) q ∧
    t.1.folds < 64 ∧ rawInput k.app seed t.1 q = addr ∧
    Bounded k.app seed t.1 x ∧ Bounded k.app seed t.1 y ∧ x.1 ≠ y.1 ∧
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = false ∧
    kernel k.app seed (difference l v x) = false ∧ kernel k.app seed (difference l v y) = false ∧
    let G := leafOracle k.app seed q
    mix k.app seed (ch k.app seed G t.1).lam (claim k.app seed t.1 b) =
      mix k.app seed (ch k.app seed G t.1).lam (actual k.app seed G t.1 (candidate x y) b)

open CheckpointPairRound CheckpointFullRetry in
theorem replay_projection_loss (A : OracleComp Mixed (Option (Submission k.app seed))) (r : Submission k.app seed)
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p) (short : r.1.folds < 64)
    (l v : Leaf) (bl : Bounded k.app seed r.1 l) (bv : Bounded k.app seed r.1 v) (ne : l.1 ≠ v.1)
    (b : Bool) (wrong : claim k.app seed r.1 b ≠ actual k.app seed H r.1 (candidate l v) b) :
    let x := rawInput k.app seed r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      ∀ (N padding : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
      let q := fun coin => replace p x (sampleOutput s.before free padding coin).val
      (𝔼 coin, if ReplayProjection k A x r l v b (q coin) then (1:ℝ) else 0) ≤
        CheckpointLambdaUniform.rootLoss N + 1/2^padding := by
  intro x
  obtain ⟨s,site,old,fresh,rate⟩ := sampled_reading k (candidate l v) p b r A returned clean wrong
  obtain ⟨s',found,_,_,logged,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed) (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r
    ((CheckpointSavedPair.raw_value k A p).symm.trans returned) clean
  cases RoK.SelectedCheckpoint.Result.found.inj (found.symm.trans site)
  refine ⟨s,site,old,fresh,fun N padding size room => ?_⟩
  intro free q
  apply le_trans _ (rate N padding size room)
  apply Finset.expect_le_expect
  intro coin _
  split
  next good =>
    obtain ⟨t,z,w,got,cq,depth,addr,bz,bw,diff,digest,one,two,holds⟩ := good
    have agree := replace_agrees (⟨p,old⟩ : Completion s.before) fresh (sampleOutput s.before free padding coin)
    rcases replay_readings k p A (q coin) r t s returned got clean cq short depth site agree addr.symm
      l v z w bl bv bz bw ne diff with hit | hit | hit | ⟨_,_,pair⟩
    · exact (Bool.false_ne_true (digest.symm.trans hit)).elim
    · exact (Bool.false_ne_true (one.symm.trans hit)).elim
    · exact (Bool.false_ne_true (two.symm.trans hit)).elim
    obtain ⟨claimed,read⟩ := pair b
    have address := (stable (q coin) agree).1
    obtain ⟨beta,rho⟩ := fields_of_prefix k.app seed r.1 r.1 p (q coin) rfl (fun e he => agree e (logged e he))
    have fixRead : actual k.app seed (leafOracle k.app seed (q coin)) r.1 (candidate l v) b =
        actual k.app seed H r.1 (candidate l v) b := by simp only [actual,readings,←beta,←rho]
    have point := CheckpointLambdaBlock.file_challenge k.app seed r.1 (q coin)
    have point' := CheckpointLambdaBlock.file_challenge k.app seed t.1 (q coin)
    change rawInput k.app seed r.1 (q coin) = x at address
    rw [address] at point
    rw [addr] at point'
    change mix _ _ _ _ = mix _ _ _ _ at holds
    rw [←claimed,←read,←fixRead,←(point.trans point'.symm)] at holds
    exact le_of_eq (ite_eq_left holds).symm
  next => dsimp only; split <;> norm_num

end

open CheckpointRoundBlock CheckpointPermutation CheckpointFullOutput CheckpointBlockExposure
  HistoryAdaptiveFork.ChosenFile.Retry OracleSpec OracleComp
open scoped BigOperators Classical

open CheckpointKernelCheck CheckpointPairCertificate CheckpointPredecessor CheckpointFinalBlock in
theorem replay_round (j : Fin 25) (A : OracleComp Mixed (Option (Submission k.app seed))) (q : Equiv.Perm Block)
    (r t : Submission k.app seed) (s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)))
    (one : (CheckpointSavedPair.raw k A).run p = some r) (two : (CheckpointSavedPair.raw k A).run q = some t)
    (cp : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (cq : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) q)
    (short : r.1.folds < 64) (short' : t.1.folds < 64)
    (site : (RoK.SelectedCheckpoint.inspect (rawInput k.app seed j r.1 p)
      (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : Agrees q s.before) (same : rawInput k.app seed j r.1 p = rawInput k.app seed j t.1 q)
    (l v x y : Leaf) (bl : Bounded k.app seed r.1 l) (bv : Bounded k.app seed r.1 v)
    (bx : Bounded k.app seed t.1 x) (by' : Bounded k.app seed t.1 y)
    (ne : l.1 ≠ v.1) (distinct : x.1 ≠ y.1) :
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = true ∨
    kernel k.app seed (difference l v x) = true ∨ kernel k.app seed (difference l v y) = true ∨
    (candidate l v = candidate x y ∧ discrepancy k.app seed H r.1 (candidate l v) j =
      discrepancy k.app seed (leafOracle k.app seed q) t.1 (candidate x y) j) := by
  obtain ⟨ops,alpha,beta,gamma,prior,_,st | collision⟩ := CheckpointRoundBlock.returned_matching k.app seed j A p q r t s
    ((CheckpointSavedPair.raw_value k A p).symm.trans one) ((CheckpointSavedPair.raw_value k A q).symm.trans two)
    cp cq short short' site agree same
  · have run := congrArg (fun z => z.acc) st
    have matchCm : Matches k.app seed r.1 t.1 := ⟨congrArg (fun z => z.cm) run,congrArg (fun z => z.fresh) st⟩
    rcases CheckpointPairComparison.bounded_pairs k.app seed r.1 l v x y bl bv (transport k.app seed matchCm bx)
      (transport k.app seed matchCm by') ne distinct with eq | left | right
    · refine .inr (.inr (.inr ⟨eq.symm,?_⟩))
      have pub := congrArg (fun z => z.state) st
      change r.1.running = t.1.running at run
      change r.1.fresh.2 = t.1.fresh.2 at pub
      have key : CheckpointRound.addr k.app seed r.1 j = CheckpointRound.addr k.app seed t.1 j := by
        rw [CheckpointRoundBlock.at_address,CheckpointRoundBlock.at_address,ops]
      have targetEq : recoveredTarget k.app seed H r.1 (candidate l v) =
          recoveredTarget k.app seed (leafOracle k.app seed q) t.1 (candidate x y) := by
        simp only [recoveredTarget,CheckpointTrueRound.target,lane,run,pub,eq]
        rw [alpha,beta,gamma]
      apply congrArg₂ (· - ·) (common_message k.app seed _ _ _ _ j key st beta gamma prior)
      rw [targetEq]
      apply congrArg ((honest _) j)
      funext i
      exact prior ⟨i.val,by omega⟩ i.isLt
    · exact .inr (.inl left)
    · exact .inr (.inr (.inl right))
  · exact .inl (CheckpointReplayMatch.checked_digest k.app seed r.1 t.1 collision)

theorem prefix_crossing (j : Fin 25) (h : Hist Block)
    (old : Agrees p h) (logged : ∀ e ∈ (CheckpointRoundBlock.program k.app seed j f).trace p, e ∈ h)
    (fresh : rawInput k.app seed j f p ∉ h.map Prod.fst) (cross : Crosses k.app seed H f uv j)
    (N : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    let x := rawInput k.app seed j f p
    (𝔼 y : Unused h, if Crosses k.app seed (leafOracle k.app seed (replace p x y.val)) f uv j
      then (1:ℝ) else 0) ≤ CheckpointRoundUniform.rootLoss N := by
  intro x
  let d := CheckpointRealRound.discrepancy k.app seed H f uv j
  have mass := CheckpointRoundUniform.unused_root d cross.1 (round_degree ..) h N size room
  apply le_trans _ mass
  apply Finset.expect_le_expect
  intro y _
  let q := replace p x y.val
  have agree := replace_agrees (⟨p,old⟩ : Completion h) fresh y
  obtain ⟨α,β,γ,prior⟩ := CheckpointRoundBlock.prior k.app seed j f f p q rfl (fun e he => agree e (logged e he))
  let G := leafOracle k.app seed q
  have targetEq : recoveredTarget k.app seed H f uv = recoveredTarget k.app seed G f uv := by
    dsimp only [recoveredTarget,CheckpointTrueRound.target,G]
    rw [α,β,γ]
  have shared : d = CheckpointRealRound.discrepancy k.app seed G f uv j := by
    apply congrArg₂ (· - ·) (common_message k.app seed H G f f j rfl rfl β γ prior)
    rw [targetEq]
    apply congrArg ((honest _) j)
    funext i
    exact prior ⟨i.val,by omega⟩ i.isLt
  have point := file_challenge k.app seed j f q
  change (ch k.app seed G f).ρ j = CheckpointRoundUniform.scalar (q (rawInput k.app seed j f q)) at point
  have fixed : rawInput k.app seed j f q = x := congrArg (fun out => out.1.block)
    (CheckpointFinalBlock.replay_trace (CheckpointRoundBlock.program k.app seed j f) p q (fun e he => agree e (logged e he))).1
  rw [fixed,show q x = y.val from replace_at ..] at point
  split
  next crossing =>
    have z := crossing.2
    change (CheckpointRealRound.discrepancy k.app seed G f uv j).eval ((ch k.app seed G f).ρ j) = 0 at z
    rw [←shared,point] at z
    rw [ite_eq_left z]
  next => split <;> norm_num

theorem retry_crossing (j : Fin 25) (r : Submission k.app seed)
    (A : OracleComp Mixed (Option (Submission k.app seed)))
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (cross : Crosses k.app seed H r.1 uv j) :
    let x := rawInput k.app seed j r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ ∀ N : ℕ, s.before.length ≤ N → N < Params.v1Modulus^16 →
      (𝔼 y : Unused s.before, if Crosses k.app seed (leafOracle k.app seed (replace p x y.val)) r.1 uv j
        then (1:ℝ) else 0) ≤ CheckpointRoundUniform.rootLoss N := by
  intro x
  obtain ⟨s,site,old,fresh,logged,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed j) (tail k.app seed j) (file_ops k.app seed j) (query k.app seed j) p A r
    ((CheckpointSavedPair.raw_value k A p).symm.trans returned) clean
  refine ⟨s,site,old,fresh,fun N size room => ?_⟩
  exact prefix_crossing k r.1 uv p j s.before old logged fresh cross N size room

open CheckpointPairRound CheckpointFullRetry in
theorem sampled_crossing (j : Fin 25) (r : Submission k.app seed) (A : OracleComp Mixed (Option (Submission k.app seed)))
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (cross : Crosses k.app seed H r.1 uv j) :
    let x := rawInput k.app seed j r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      ∀ (N padding : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
      let q := fun b => replace p x (sampleOutput s.before free padding b).val
      (𝔼 b, if Crosses k.app seed (leafOracle k.app seed (q b)) r.1 uv j then (1:ℝ) else 0) ≤
        CheckpointRoundUniform.rootLoss N + 1/2^padding := by
  intro x
  obtain ⟨s,site,old,fresh,rate⟩ := retry_crossing k uv p j r A returned clean cross
  refine ⟨s,site,old,fresh,fun N padding size room => ?_⟩
  intro free q
  let test := fun y : Unused s.before => if Crosses k.app seed (leafOracle k.app seed (replace p x y.val)) r.1 uv j then (1:ℝ) else 0
  change (𝔼 b, test (sampleOutput s.before free padding b)) ≤ _
  rw [Fintype.expect_equiv (samplerBits s.before free padding) (fun b => test (sampleOutput s.before free padding b)) (fun t => test (draw blockCodec s.before free (CheckpointFullTrial.padding s.before padding) t)) (fun _ => rfl)]
  have gap := (abs_le.mp (draw_bias blockCodec s.before free (CheckpointFullTrial.padding s.before padding) test
    (fun _ => by dsimp only [test]; split <;> norm_num) (fun _ => by dsimp only [test]; split <;> norm_num))).2
  have mass : (𝔼 y, test y) ≤ CheckpointRoundUniform.rootLoss N := rate N size room
  linarith [CheckpointFullTrial.bias s.before padding]

open CheckpointKernelCheck in
def ReplayCrossing (j : Fin 25) (A : OracleComp Mixed (Option (Submission k.app seed))) (addr : Block)
    (r : Submission k.app seed) (l v : Leaf) (q : Equiv.Perm Block) : Prop :=
  ∃ (t : Submission k.app seed) (x y : Leaf),
    (CheckpointSavedPair.raw k A).run q = some t ∧ CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) q ∧
    t.1.folds < 64 ∧ rawInput k.app seed j t.1 q = addr ∧
    Bounded k.app seed t.1 x ∧ Bounded k.app seed t.1 y ∧ x.1 ≠ y.1 ∧
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = false ∧
    kernel k.app seed (difference l v x) = false ∧ kernel k.app seed (difference l v y) = false ∧
    Crosses k.app seed (leafOracle k.app seed q) t.1 (candidate x y) j

open CheckpointPairRound CheckpointFullRetry in
theorem replay_crossing_loss (j : Fin 25) (A : OracleComp Mixed (Option (Submission k.app seed))) (r : Submission k.app seed)
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p) (short : r.1.folds < 64)
    (l v : Leaf) (bl : Bounded k.app seed r.1 l) (bv : Bounded k.app seed r.1 v) (ne : l.1 ≠ v.1) :
    let x := rawInput k.app seed j r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      ∀ (N padding : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
      let q := fun coin => replace p x (sampleOutput s.before free padding coin).val
      (𝔼 coin, if ReplayCrossing k j A x r l v (q coin) then (1:ℝ) else 0) ≤
        CheckpointRoundUniform.rootLoss N + 1/2^padding := by
  intro x
  obtain ⟨s,site,old,fresh,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed j) (tail k.app seed j) (file_ops k.app seed j) (query k.app seed j) p A r
    ((CheckpointSavedPair.raw_value k A p).symm.trans returned) clean
  refine ⟨s,site,old,fresh,fun N padding size room => ?_⟩
  intro free q
  let d := discrepancy k.app seed H r.1 (candidate l v) j
  let test (y : Unused s.before) : ℝ := if d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y.val) = 0 then 1 else 0
  have mass : (𝔼 y, test y) ≤ CheckpointRoundUniform.rootLoss N := by
    by_cases zero : d = 0
    · simp only [test,zero,ne_eq,not_true_eq_false,false_and,ite_false,Finset.expect_const_zero]
      unfold CheckpointRoundUniform.rootLoss
      positivity
    · simpa only [test,ne_eq,zero,not_false_eq_true,true_and] using
        CheckpointRoundUniform.unused_root d zero (round_degree ..) s.before N size room
  have per (coin : CheckpointFullTrial.Coin padding) :
      (if ReplayCrossing k j A x r l v (q coin) then (1:ℝ) else 0) ≤ test (sampleOutput s.before free padding coin) := by
    split
    next hit =>
      obtain ⟨t,z,w,sent,cq,depth,addr,bz,bw,di,dig,one,two,cross⟩ := hit
      have agree := replace_agrees (⟨p,old⟩ : Completion s.before) fresh (sampleOutput s.before free padding coin)
      rcases replay_round k p j A (q coin) r t s returned sent clean cq short depth site agree addr.symm
        l v z w bl bv bz bw ne di with hit | hit | hit | ⟨_,eqn⟩
      · exact (Bool.false_ne_true (dig.symm.trans hit)).elim
      · exact (Bool.false_ne_true (one.symm.trans hit)).elim
      · exact (Bool.false_ne_true (two.symm.trans hit)).elim
      have point := CheckpointRoundBlock.file_challenge k.app seed j t.1 (q coin)
      change _ = CheckpointRoundUniform.scalar (q coin (rawInput k.app seed j t.1 (q coin))) at point
      rw [addr,show q coin x = _ from replace_at ..] at point
      change _ ≠ 0 ∧ _ at cross
      rw [←eqn,point] at cross
      exact le_of_eq (ite_eq_left cross).symm
    next => unfold test; split <;> norm_num
  have gap := (abs_le.mp (draw_bias blockCodec s.before free (CheckpointFullTrial.padding s.before padding) test
    (fun _ => by unfold test; split <;> norm_num) (fun _ => by unfold test; split <;> norm_num))).2
  calc
    _ ≤ 𝔼 coin, test (sampleOutput s.before free padding coin) := Finset.expect_le_expect (fun coin _ => per coin)
    _ ≤ _ := by
      rw [Fintype.expect_equiv (samplerBits s.before free padding) (fun b => test (sampleOutput s.before free padding b))
        (fun t => test (draw blockCodec s.before free (CheckpointFullTrial.padding s.before padding) t)) (fun _ => rfl)]
      linarith only [gap,mass,CheckpointFullTrial.bias s.before padding]

end ProtogaLattice.Exec.IVC.CheckpointScanResidual
