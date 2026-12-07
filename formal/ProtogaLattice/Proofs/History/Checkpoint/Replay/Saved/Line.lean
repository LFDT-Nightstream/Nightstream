import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Site

/-! # Seeded Module-SIS evidence from two checked continuations of a failed predecessor row -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedLine
open Math Relations Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  CheckpointPrefixProjection CheckpointEmbeddedSite CheckpointKernelCheck
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

noncomputable def savedLeaf (i : Input k.lane.types) (W : k.lane.types.RunningWitness) : Leaf :=
  ((laneChallenges k.lane.xof (CheckpointPrefixRow.transcript k i) i.proof).c.toRq,fun j => (W j).toRq)

set_option maxRecDepth 5000 in
theorem bounded (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) :
    let io := (k.app.relation seed).read w
    0 < io.1.iteration → f.running.cm = io.2.runningNext.cm →
      Bounded k.app seed (embeddedFile k io.1) (savedLeaf k io.1 W) := by
  intro io pos same
  have step := (ReachableTerminal.circuit k.app seed f.fresh w opened.2).1
  change k.lane.scheme.Transition io.1 io.2 at step
  obtain ⟨zero,_,_⟩ | ⟨_,_,verify⟩ := step.2.2.2
  · exact (pos.ne' zero).elim
  have computed := ((k.lane.scheme_verify_eq_some_iff_holds (by decide) ..).mp verify).2.2
  let c := laneChallenges k.lane.xof (CheckpointPrefixRow.transcript k io.1) io.1.proof
  have rel := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key
    (v1LaneGamma f.folds) f.running W).mp opened.1
  refine ⟨?_,rel.1.trans ?_,(CheckpointAdaptiveRow.saved_opening k f W w opened).2⟩
  · rw [Params.nega64ChallengeSet_C]
    exact toRq_sampleChallenge_mem (by decide) _
  · funext j
    change RqC.toRq (f.running.cm j) = RqC.toRq (io.1.running.cm j) + c.c.toRq * RqC.toRq (io.1.fresh.1 j)
    rw [same,computed]
    exact (RqC.toRq_add (io.1.running.cm j) (c.c * io.1.fresh.1 j)).trans
      (congrArg (RqC.toRq (io.1.running.cm j) + ·) (RqC.toRq_mul c.c (io.1.fresh.1 j)))

local notation "R" => RqC Params.v1Modulus 64

theorem row_line (i : Input k.lane.types) (ch : Challenges) (a c x y : R) (W V : k.lane.types.RunningWitness)
    (unit : IsUnit (x-y))
    (left : CheckpointPrefixProjection.residual k i ch (W+x • V) a x = 0)
    (right : CheckpointPrefixProjection.residual k i ch (W+y • V) a y = 0) :
    CheckpointPrefixProjection.residual k i ch (W+c • V) a c = 0 := by
  rw [along_line] at left right ⊢
  let slope := part k (output k i ch 0 0) 1 i.proof.Y1 V 0 +
    (ch.σ + a*ch.δ) * part k (output k i ch 0 0) 1 i.proof.Y1 V 1
  have er : (x-y)*slope = 0 := by unfold slope; linear_combination left - right
  have zero := unit.mul_right_inj.mp (er.trans (mul_zero _).symm)
  change _ + c*slope = 0
  change _ + x*slope = 0 at left
  simpa only [zero,mul_zero,add_zero] using left

theorem pair (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (l v : Leaf) (distinct : l.1 ≠ v.1) :
    let io := (k.app.relation seed).read w
    let z := savedLeaf k io.1 W
    let file := embeddedFile k io.1
    0 < io.1.iteration → f.running.cm = io.2.runningNext.cm →
    Bounded k.app seed file l → Bounded k.app seed file v →
      CheckpointTreeRows.OnLine l v z ∨
      keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (difference l v z))) := by
  intro io z file pos same left right
  rcases CheckpointPairComparison.third k.app seed file l v z left right (bounded k f W w opened pos same) distinct with line | collision
  · exact .inl line
  · let d := difference l v z
    exact .inr ⟨d,vectorRoundtrip (by decide) d,Eq.mp (v1Break_eq k.app seed d) ((kernel_iff k.app seed d).mp collision)⟩
noncomputable def liftWitness (v : HistoryAdaptiveFork.RingVector) : k.lane.types.RunningWitness :=
  fun j => RqC.ofRq (v j)

theorem lift_line (l v z : Leaf) (line : CheckpointTreeRows.OnLine l v z) :
    liftWitness k z.2 = liftWitness k (CheckpointPredecessor.candidate l v).1 +
      RqC.ofRq z.1 • liftWitness k (CheckpointPredecessor.candidate l v).2 := by
  funext j
  apply RqC.toRq_injective
  simpa only [liftWitness,Pi.add_apply,Pi.smul_apply,smul_eq_mul,RqC.toRq_add,RqC.toRq_mul,RqC.toRq_ofRq] using
    (show z.2 j = _ from congrFun line j)

attribute [local irreducible] Params.nega64ChallengeSet in
set_option maxRecDepth 5000 in
theorem failed_pair (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (l v : Leaf) (distinct : l.1 ≠ v.1) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let ch := challenges k i CheckpointDeployedWorld.world
    let file := embeddedFile k i
    0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    Bounded k.app seed file l → Bounded k.app seed file v →
    CheckpointPrefixProjection.residual k i ch (liftWitness k l.2) ch.αF (RqC.ofRq l.1) = 0 →
    CheckpointPrefixProjection.residual k i ch (liftWitness k v.2) ch.αF (RqC.ofRq v.1) = 0 →
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed
      (seedBits (RqC.encodeVec (difference l v (savedLeaf k i W)))) := by
  intro io i ch file pos eqcm fail bl bv rl rv
  rcases pair k f W w opened l v distinct pos eqcm bl bv with line | win
  · exfalso
    let z := savedLeaf k i W
    have unit := Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ bv.1 distinct
    have first : CheckpointTreeRows.OnLine l v l := (sub_add_cancel _ _).symm
    have second : CheckpointTreeRows.OnLine l v v :=
      (on_line l.1 v.1 v.1 l.2 v.2 v.2 unit).mp (by module)
    rw [lift_line k l v l first] at rl
    rw [lift_line k l v v second] at rv
    have inv : IsUnit (RqC.ofRq l.1 - RqC.ofRq v.1) := by
      apply isUnit_iff_exists_inv.mpr
      refine ⟨RqC.ofRq (Ring.inverse (l.1-v.1)),RqC.toRq_injective ?_⟩
      simpa only [RqC.toRq_mul,RqC.toRq_sub,RqC.toRq_ofRq,RqC.toRq_one] using Ring.mul_inverse_cancel _ unit
    have zero := row_line k i ch ch.αF ch.c _ _ _ _ inv rl rv
    have chal : RqC.ofRq z.1 = ch.c := by
      apply RqC.toRq_injective
      rw [RqC.toRq_ofRq]
      change _ = (challenges k i CheckpointDeployedWorld.world).c.toRq
      simp only [z,savedLeaf,challenges,CheckpointDeployedWorld.oracle,laneChallenges,LaneReplyFork.withOracle_reads]
      rfl
    have witness : liftWitness k z.2 = W := by
      funext j; apply RqC.toRq_injective; exact RqC.toRq_ofRq _
    have original := lift_line k l v z line
    rw [witness,chal] at original
    rw [←original] at zero
    exact CheckpointSavedSite.failed_row k f W w opened.2 pos fail zero
  · exact win

open CheckpointBlockLeaf CheckpointRoundCausal HistoryAddressResume HistoryByteSubmission
  CheckpointSupport HistoryJointOracle OracleComp

private theorem decide_row (U : k.lane.types.Running) (V : k.lane.types.RunningWitness) (limit : ℕ)
    (ok : laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key limit U V = true) :
    CheckpointInnerPrefix.rowSum k U V = U.e := by
  simp only [laneDecide,Bool.and_eq_true,withTab,decide_eq_true_eq] at ok
  exact ok.1.2

theorem decision_row (f : FoldClaim k.lane.types) (V : k.lane.types.RunningWitness) (C : Challenges)
    (accepted : decision k.app seed f V C = true) :
    let next := laneOut k.lane.idx k.lane.bits (HistoryFoldCollision.fileStatement k.app seed f) C f.proof
    CheckpointInnerPrefix.rowSum k next V = next.e := by
  intro next
  apply decide_row k next V (v1LaneGamma (f.folds+1))
  exact (Bool.and_eq_true_iff.mp accepted).2

open CheckpointFullOutput CheckpointPermutation CheckpointFinalBlock
local notation "pinned" => CheckpointDeployedWorld.world

noncomputable def worldLeaf (i : Input k.lane.types) (q : Equiv.Perm Block) (V : k.lane.types.RunningWitness) :=
  CheckpointLeaf.read k.app seed (leafOracle k.app seed q) (embeddedFile k i,V)

def worldAccepts (i : Input k.lane.types) (q : Equiv.Perm Block) (V : k.lane.types.RunningWitness) : Prop :=
  evalWithAnswerFn (answer (leafOracle k.app seed q)) (check k.app seed (embeddedFile k i,V)) = true

theorem world_row (i : Input k.lane.types) (h : Hist Block) (q : Completion h) (V : k.lane.types.RunningWitness)
    (ok : worldAccepts k i q.val V) :
    let x := finalInput k.app seed (embeddedFile k i) pinned
    let orig := challenges k i pinned
    let z := worldLeaf k i q.val V
    atSite k h x i pinned → CheckpointFinalEntry.decode (alphaWords (q.val x)) = orig.αF →
    CheckpointPrefixProjection.residual k i orig (liftWitness k z.2) orig.αF (RqC.ofRq z.1) = 0 := by
  intro x orig z site alpha
  let f := embeddedFile k i
  let G := leafOracle k.app seed q.val
  let H := leafOracle k.app seed pinned
  let C := ch k.app seed G f
  have data := (decision_iff k.app seed f V (LaneReplyFork.withOracle k.lane.xof G)).2
    ((checked_row k.app seed G (f,V)).1 ok)
  have row := decision_row k f V C data
  have st : CheckpointPrefixRow.transcript k i = HistoryFoldCollision.fileStatement k.app seed f := by
    simp only [CheckpointPrefixRow.transcript,HistoryFoldCollision.fileStatement,embeddedFile,f,site.1]
  have base : orig = ch k.app seed H f := by
    unfold orig challenges ch
    rw [st]
    rfl
  have old := CheckpointBlockWide.original_challenges k.app seed f pinned q.val
    (fun e mem => q.property e (site.2.2.2 e mem))
  change C = {ch k.app seed H f with αF := CheckpointFinalEntry.decode (alphaWords (q.val x)), c := CheckpointFinalEntry.decode (finalWords (q.val x))} at old
  rw [←base,alpha] at old
  have cv := congrArg StackChallenges.c old
  change C.c = CheckpointFinalEntry.decode (finalWords (q.val x)) at cv
  rw [←cv] at old
  have wit : liftWitness k z.2 = V := funext fun j => RqC.ofRq_toRq _
  have val : RqC.ofRq z.1 = C.c := RqC.ofRq_toRq _
  unfold CheckpointPrefixProjection.residual output
  rw [wit,val,←old,st,sub_eq_zero]
  exact row

theorem world_pair (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (h : Hist Block) (p q : Completion h) (V U : k.lane.types.RunningWitness) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    let a := (challenges k i pinned).αF
    atSite k h x i pinned → 0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    CheckpointFinalEntry.decode (alphaWords (p.val x)) = a → CheckpointFinalEntry.decode (alphaWords (q.val x)) = a →
    worldAccepts k i p.val V → worldAccepts k i q.val U → (worldLeaf k i p.val V).1 ≠ (worldLeaf k i q.val U).1 →
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed
      (seedBits (RqC.encodeVec (difference (worldLeaf k i p.val V) (worldLeaf k i q.val U) (savedLeaf k i W)))) := by
  intro io i x a site pos same failed ap aq left right sep
  exact failed_pair k f W w opened _ _ sep pos same failed (CheckpointLeaf.bounded k.app seed _ _ left)
    (CheckpointLeaf.bounded k.app seed _ _ right) (world_row k i h p V left site ap) (world_row k i h q U right site aq)
theorem transfer_world (h : Hist Block) (x : Block) (q : Completion h) (i j : Input k.lane.types)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (hi : atSite k h x i pinned) (hj : atSite k h x j q.val) (V : k.lane.types.RunningWitness)
    (ok : worldAccepts k j q.val V) : worldAccepts k i q.val V ∨ digestCollision k i j := by
  let f := embeddedFile k i
  let g := embeddedFile k j
  let G := leafOracle k.app seed q.val
  have blocks := CheckpointBlockMatch.same_added k.app seed f g pinned q.val h unique hi.2.2.2 hj.2.2.2
    (hi.2.2.1.trans hj.2.2.1.symm)
  have same := CheckpointBlockMatch.matching_checkpoints k.app seed f g hi.2.1 hj.2.1 blocks
  have verified := (checked_row k.app seed G (g,V)).mp ok
  rcases HistoryCheckpointBytes.same_verification k.app seed f same hi.2.1 _ V verified with yes | collision
  · exact .inl ((checked_row k.app seed G (f,V)).mpr yes)
  · exact .inr collision

private theorem world_value (h : Hist Block) (i : Input k.lane.types) (t : Completion h)
    (B : k.lane.types.RunningWitness) (original : atSite k h (finalInput k.app seed (embeddedFile k i) pinned) i pinned) :
    let x := finalInput k.app seed (embeddedFile k i) pinned
    (worldLeaf k i t.val B).1 = (CheckpointFinalEntry.decode (finalWords (t.val x))).toRq := by
  intro x
  let file := embeddedFile k i
  have same : finalInput k.app seed file t.val = x := replay_input pinned (tag k.app seed)
    (beforeF k.app seed file) (RqC.encodeVec i.proof.F) t.val (fun e mem => t.property e (original.2.2.2 e mem))
  exact (leaf_challenge k.app seed t.val (file,B)).trans
    (congrArg (fun y => (CheckpointFinalEntry.decode (finalWords (t.val y))).toRq) same)

theorem returned_pair (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (h : Hist Block) (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (p q : Completion h) (j m : Input k.lane.types) (V U : k.lane.types.RunningWitness) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    let a := (challenges k i pinned).αF
    atSite k h x i pinned → 0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    atSite k h x j p.val → atSite k h x m q.val →
    CheckpointFinalEntry.decode (alphaWords (p.val x)) = a → CheckpointFinalEntry.decode (alphaWords (q.val x)) = a →
    worldAccepts k j p.val V → worldAccepts k m q.val U →
    CheckpointFinalEntry.decode (finalWords (p.val x)) ≠ CheckpointFinalEntry.decode (finalWords (q.val x)) →
    digestCollision k i j ∨ digestCollision k i m ∨
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed
      (seedBits (RqC.encodeVec (difference (worldLeaf k i p.val V) (worldLeaf k i q.val U) (savedLeaf k i W)))) := by
  intro io i x a original pos same fail siteP siteQ ap aq left right sep
  rcases transfer_world k h x p i j unique original siteP V left with l | clash
  · rcases transfer_world k h x q i m unique original siteQ U right with r | clash
    · refine .inr (.inr (world_pair k f W w opened h p q V U original pos same fail ap aq l r ?_))
      rw [world_value k h i p V original,world_value k h i q U original]
      exact fun eq => sep (RqC.toRq_injective eq)
    · exact .inr (.inl clash)
  · exact .inl clash

open OracleComp OracleSpec CheckpointBlockExposure CheckpointBlockMatch RoK.SelectedCheckpoint

noncomputable def reportedInput (i : Input k.lane.types) (r : Submission k.app seed) : Input k.lane.types :=
  { i with
    key := k.lane.scheme.key
    iteration := r.1.folds+1
    running := r.1.running
    fresh := r.1.fresh
    proof := r.1.proof }

open CheckpointBlockWork CheckpointVerifierBudget

theorem input_calls_le_row (f : File k.app seed) : inputCalls k.app seed f ≤ rowCost k.app seed := by
  exact (CheckpointPairCalls.address_callBound k.app seed f).trans
    ((callBound_words _ 40).trans (checkpoint_words k.app seed f))

noncomputable def tryAt (A : OracleComp Mixed (Option (Submission k.app seed))) (x : Block) :
    Program Block (Option (Submission k.app seed)) :=
  (forward (simulateQ (lower k.app seed) (verified k.app seed A))).bind fun
    | none => pure none
    | some r => (fun addr => if addr = x then some r else none) <$> inputProgram k.app seed r.1

theorem tryAt_return (A : OracleComp Mixed (Option (Submission k.app seed))) (x : Block)
    (p : Equiv.Perm Block) (r : Submission k.app seed) :
    (tryAt k A x).run (RoK.PermQuery.answer p) = some r ↔
      evalWithAnswerFn (answers p) (simulateQ (lower k.app seed) (verified k.app seed A)) = some r ∧
      finalInput k.app seed r.1 p = x := by
  rw [tryAt,RoK.OracleComp.run_bind,forward_run]
  cases got : evalWithAnswerFn (answers p) (simulateQ (lower k.app seed) (verified k.app seed A)) with
  | none => change none = some r ↔ none = some r ∧ _; simp
  | some t =>
    rw [RoK.OracleComp.run_map,input_value]
    by_cases eq : finalInput k.app seed t.1 p = x <;> simp [eq] <;> grind

set_option maxHeartbeats 2000000 in
theorem tryAt_cost (A : OracleComp Mixed (Option (Submission k.app seed))) (x : Block) (S : ℕ)
    (budget : MixedBound A S) :
    (tryAt k A x).QueryBound (S + 34 * rowCost k.app seed) := by
  rw [show S + 34 * rowCost k.app seed = (S + 33 * rowCost k.app seed) + rowCost k.app seed by omega]
  apply (mixed_bound k.app seed _ _ (verified_budget k.app seed A S budget)).bind
    (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro out _
  cases out with
  | none => exact .pure _ _
  | some r => exact ((input_bound k.app seed r.1).mono (input_calls_le_row k r.1)).map

set_option maxHeartbeats 2000000 in
theorem tryAt_site (A : OracleComp Mixed (Option (Submission k.app seed))) (i : Input k.lane.types)
    (s : Site Block (Option (Submission k.app seed))) (x : Block)
    (found : (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s)
    (p : Completion s.before) (r : Submission k.app seed)
    (hit : (tryAt k A x).run (RoK.PermQuery.answer p.val) = some r) (clean : Clean k.app seed (guarded k A) p.val) :
    atSite k s.before x (reportedInput k i r) p.val ∧ worldAccepts k (reportedInput k i r) p.val r.2 := by
  obtain ⟨returned,addr⟩ := (tryAt_return k A x p.val r).mp hit
  obtain ⟨raw,ok⟩ := (verified_row k.app seed p.val A r).mp returned
  have depth := CheckpointFileSchedule.accepted_index k.app seed r.1 ok
  refine ⟨report_site k A pinned s x found p _ ⟨rfl,depth,addr,clean,r,raw,rfl,rfl,rfl,rfl⟩,?_⟩
  exact (checked_row k.app seed _ _).mpr ok

theorem tryAt_pair (A : OracleComp Mixed (Option (Submission k.app seed))) (f : FoldClaim k.lane.types)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (s : Site Block (Option (Submission k.app seed))) (p q : Completion s.before)
    (r t : Submission k.app seed) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    let a := (challenges k i pinned).αF
    (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s →
    RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before → atSite k s.before x i pinned →
    0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    Clean k.app seed (guarded k A) p.val → Clean k.app seed (guarded k A) q.val →
    CheckpointFinalEntry.decode (alphaWords (p.val x)) = a → CheckpointFinalEntry.decode (alphaWords (q.val x)) = a →
    CheckpointFinalEntry.decode (finalWords (p.val x)) ≠ CheckpointFinalEntry.decode (finalWords (q.val x)) →
    (tryAt k A x).run (RoK.PermQuery.answer p.val) = some r →
    (tryAt k A x).run (RoK.PermQuery.answer q.val) = some t →
    digestCollision k i (reportedInput k i r) ∨ digestCollision k i (reportedInput k i t) ∨
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed
      (seedBits (RqC.encodeVec (difference (worldLeaf k i p.val r.2) (worldLeaf k i q.val t.2) (savedLeaf k i W)))) := by
  intro io i x a found unique orig pos same fail cp cq ap aq sep hr ht
  obtain ⟨rp,okp⟩ := tryAt_site k A i s x found p r hr cp
  obtain ⟨rq,okq⟩ := tryAt_site k A i s x found q t ht cq
  exact returned_pair k f W w opened s.before unique p q _ _ r.2 t.2 orig pos same fail rp rq ap aq okp okq sep

open Finset Fintype
open CheckpointFinalEntry (decode atom)
open scoped BigOperators Classical

set_option maxHeartbeats 1000000 in
private theorem distinct_returns (good : CheckpointFinalBlock.Words → Prop) :
    let rate := 𝔼 y : CheckpointFinalBlock.Words, if good y then (1:ℝ) else 0
    rate * (rate - (1+1/2^171)/5^64) ≤
      𝔼 y : CheckpointFinalBlock.Words, 𝔼 t : CheckpointFinalBlock.Words, if good y ∧ good t ∧ decode t ≠ decode y then (1:ℝ) else 0 := by
  intro rate
  let loss : ℝ := (1+1/2^171)/5^64
  change rate * (rate-loss) ≤ _
  change (𝔼 y : CheckpointFinalBlock.Words, if good y then (1:ℝ) else 0) * (rate-loss) ≤ _
  rw [expect_mul]
  apply expect_le_expect
  intro y _
  by_cases ok : good y
  · simp only [ok,ite_true,one_mul,true_and]
    have point (t : CheckpointFinalBlock.Words) :
        (if good t then (1:ℝ) else 0) ≤ (if good t ∧ decode t ≠ decode y then 1 else 0) +
          (if decode t = decode y then 1 else 0) := by
      by_cases g : good t <;> by_cases d : decode t = decode y <;> simp [g,d]
    have avg := expect_le_expect (fun t (_ : t ∈ (univ : Finset CheckpointFinalBlock.Words)) => point t)
    rw [expect_add_distrib] at avg
    change rate ≤ _ + _ at avg
    apply sub_le_iff_le_add.mpr
    apply avg.trans
    apply add_le_add
    · exact le_rfl
    · exact atom y
  · simp [ok]

def cleanReturn (A : OracleComp Mixed (Option (Submission k.app seed))) (x : Block) (h : Hist Block)
    (y : CheckpointFinalBlock.Words) : Prop :=
  let p := retryPerm pinned x y
  withFinal (pinned x) y ∉ h.map Prod.snd ∧ Clean k.app seed (guarded k A) p ∧
    ((tryAt k A x).run (RoK.PermQuery.answer p)).isSome

theorem tryAt_pair_rate (A : OracleComp Mixed (Option (Submission k.app seed))) (x : Block) (h : Hist Block) :
    let hit := cleanReturn k A x h
    let rate := 𝔼 y, if hit y then (1:ℝ) else 0
    rate * (rate - (1+1/2^171)/5^64) ≤
      𝔼 y, 𝔼 t, if hit y ∧ hit t ∧ decode t ≠ decode y then (1:ℝ) else 0 :=
  distinct_returns (cleanReturn k A x h)

end ProtogaLattice.Exec.IVC.CheckpointSavedLine
