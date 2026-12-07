import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Line

/-! # Two predecessor retries through the original permutation oracle -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedPair
open Math Relations Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  CheckpointSavedLine CheckpointPermutation CheckpointFinalBlock CheckpointBlockEmulate
  CheckpointEmbeddedSite CheckpointFullOutput CheckpointPrefixProjection CheckpointBlockWork
  CheckpointVerifierBudget CheckpointKernelCheck OracleComp OracleSpec RoK.SelectedCheckpoint
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
local notation "Row" => Submission k.app seed

noncomputable def trial (A : OracleComp Mixed (Option Row)) (x old : Block) (y : Words) : Program Block (Option Row) :=
  Prod.fst <$> logged (Equiv.swap old (withFinal old y)) (tryAt k A x) []

noncomputable def pair (A : OracleComp Mixed (Option Row)) (x : Block) (y t : Words) :
    Program Block (Option (Block × Row × Row)) := do
  let old ← RoK.OracleComp.ask (.inl x)
  let some r ← trial k A x old y | return none
  let u ← trial k A x old t
  return u.map (old,r,·)

theorem trial_value (A : OracleComp Mixed (Option Row)) (p : Equiv.Perm Block) (x : Block) (y : Words) :
    (trial k A x (p x) y).run (RoK.PermQuery.answer p) =
      (tryAt k A x).run (RoK.PermQuery.answer (retryPerm p x y)) := by
  rw [trial,RoK.OracleComp.run_map,(simulate_law p _ _ []).1]
  rfl

theorem pair_value (A : OracleComp Mixed (Option Row)) (p : Equiv.Perm Block) (x : Block) (y t : Words) :
    (pair k A x y t).run (RoK.PermQuery.answer p) =
      ((tryAt k A x).run (RoK.PermQuery.answer (retryPerm p x y))).bind fun r =>
        ((tryAt k A x).run (RoK.PermQuery.answer (retryPerm p x t))).map (p x,r,·) := by
  change ((trial k A x (p x) y).bind _).run _ = _
  rw [RoK.OracleComp.run_bind,trial_value]
  cases (tryAt k A x).run (RoK.PermQuery.answer (retryPerm p x y)) with
  | none => rfl
  | some r =>
    change ((trial k A x (p x) t).bind _).run _ = _
    rw [RoK.OracleComp.run_bind,trial_value]
    rfl

private theorem logged_cost {α : Type} {P : Program Block α} {N : ℕ} (budget : P.QueryBound N)
    (change : Equiv.Perm Block) (prior : List (RoK.PermQuery Block × Block)) :
    (logged change P prior).QueryBound N := by
  induction budget generalizing prior with
  | pure => exact .pure _ _
  | query h ih => exact .query fun b => ih _ _

theorem pair_cost (A : OracleComp Mixed (Option Row)) (S : ℕ) (budget : MixedBound A S)
    (x : Block) (y t : Words) :
    (pair k A x y t).QueryBound (1 + 2 * (S + 34 * rowCost k.app seed)) := by
  let N := S + 34 * rowCost k.app seed
  have metered (old : Block) (v : Words) : (trial k A x old v).QueryBound N :=
    (logged_cost (tryAt_cost k A x S budget) _ []).map
  rw [show 1 + 2 * (S + 34 * rowCost k.app seed) = N + N + 1 by dsimp [N]; omega]
  apply RoK.OracleComp.QueryBound.query
  intro old
  apply (metered old y).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro out _
  cases out with
  | none => exact .pure _ _
  | some r =>
    change ((fun u : Option Row => u.map (old,r,·)) <$> trial k A x old t).QueryBound N
    exact (metered old t).map

open CheckpointPairOracle (Forward forward_bind forward_map logged_forward input_forward of_lowered)

theorem forward_only (A : OracleComp Mixed (Option Row)) (x : Block) (y t : Words) : Forward (pair k A x y t) := by
  have one (old : Block) (v : Words) : Forward (trial k A x old v) := by
    apply CheckpointPairOracle.forward_map
    apply logged_forward
    apply CheckpointPairOracle.forward_bind (of_lowered _) _
    intro out
    cases out with
    | none => exact .pure _
    | some r => exact CheckpointPairOracle.forward_map (input_forward k.app seed r) _
  apply Forward.ask
  intro old
  apply CheckpointPairOracle.forward_bind (one old y)
  intro out
  cases out with
  | none => exact .pure _
  | some r => exact CheckpointPairOracle.forward_map (one old t) _

open CheckpointFinalEntry (decode)

noncomputable def leaf (v : Words) (W : k.lane.types.RunningWitness) : Leaf :=
  ((decode v).toRq,fun j => (W j).toRq)

def evidence (i : Input k.lane.types) (W : k.lane.types.RunningWitness) (y t : Words)
    (out : Option (Block × Row × Row)) : Prop :=
  match out with
  | none => False
  | some (old,r,u) =>
    digestCollision k i (reportedInput k i r) ∨ digestCollision k i (reportedInput k i u) ∨
      keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec
        (difference (leaf k y r.2) (leaf k t u.2) (leaf k (finalWords old) W))))

private theorem statement (i : Input k.lane.types) (key : i.key = k.lane.scheme.key) :
    CheckpointPrefixRow.transcript k i = HistoryFoldCollision.fileStatement k.app seed (embeddedFile k i) := by
  simp only [CheckpointPrefixRow.transcript,HistoryFoldCollision.fileStatement,embeddedFile,key]

private theorem original_alpha (i : Input k.lane.types) (h : Hist Block) :
    let x := finalInput k.app seed (embeddedFile k i) pinned
    atSite k h x i pinned → decode (alphaWords (pinned x)) = (challenges k i pinned).αF := by
  intro x orig
  unfold challenges
  rw [statement k i orig.1]
  exact (file_challenges pinned k.app seed (embeddedFile k i)).1.symm

private theorem deployed_challenges (i : Input k.lane.types) :
    challenges k i pinned = laneChallenges k.lane.xof (CheckpointPrefixRow.transcript k i) i.proof := by
  simp only [challenges,CheckpointDeployedWorld.oracle,laneChallenges,LaneReplyFork.withOracle_reads]
  rfl

theorem original_leaf (i : Input k.lane.types) (W : k.lane.types.RunningWitness) (h : Hist Block) :
    let x := finalInput k.app seed (embeddedFile k i) pinned
    atSite k h x i pinned → savedLeaf k i W = leaf k (finalWords (pinned x)) W := by
  intro x orig
  have decoded : (challenges k i pinned).c = decode (finalWords (pinned x)) := by
    unfold challenges
    rw [statement k i orig.1]
    exact (file_challenges pinned k.app seed (embeddedFile k i)).2
  rw [deployed_challenges] at decoded
  unfold savedLeaf leaf
  rw [decoded]

set_option maxHeartbeats 1000000 in
private theorem branch_leaf (i : Input k.lane.types) (h : Hist Block) :
    let x := finalInput k.app seed (embeddedFile k i) pinned
    atSite k h x i pinned → ∀ (v : Words) (b : Completion h), b.val = retryPerm pinned x v →
      ∀ V : k.lane.types.RunningWitness, worldLeaf k i b.val V = leaf k v V := by
  intro x orig v b hb V
  have addr := replay_input pinned (tag k.app seed) (beforeF k.app seed (embeddedFile k i))
    (RqC.encodeVec i.proof.F) b.val (fun e mem => b.property e (orig.2.2.2 e mem))
  have val := CheckpointBlockLeaf.leaf_challenge k.app seed b.val (embeddedFile k i,V)
  change _ = (decode (finalWords (b.val (finalInput k.app seed (embeddedFile k i) b.val)))).toRq at val
  have words : finalWords (b.val (finalInput k.app seed (embeddedFile k i) b.val)) = v := by
    rw [show finalInput k.app seed (embeddedFile k i) b.val = x from addr,hb,retry_output,withFinal_words]
  exact congrArg (fun c => (c, fun j : Fin (2^19) => (V j).toRq)) (val.trans (congrArg (fun a => (decode a).toRq) words))

set_option maxHeartbeats 1500000 in
theorem yield (A : OracleComp Mixed (Option Row)) (f : FoldClaim k.lane.types)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (s : Site Block (Option Row)) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    let rate := 𝔼 y, if cleanReturn k A x s.before y then (1:ℝ) else 0
    (inspect x (CheckpointBlockExposure.forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s →
    RoK.Agrees pinned s.before → x ∉ s.before.map Prod.fst →
    RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before → atSite k s.before x i pinned →
    0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    rate * (rate - (1+1/2^171)/5^64) ≤ 𝔼 y, 𝔼 t, if evidence k i W y t
      ((pair k A x y t).run (RoK.PermQuery.answer pinned)) then (1:ℝ) else 0 := by
  intro io i x rate found agrees fresh unique orig pos same fail
  apply (tryAt_pair_rate k A x s.before).trans
  apply Finset.expect_le_expect
  intro y _
  apply Finset.expect_le_expect
  intro t _
  split
  next good =>
    obtain ⟨⟨freeY,cleanY,hitY⟩,⟨freeT,cleanT,hitT⟩,sep⟩ := good
    obtain ⟨r,hr⟩ := Option.isSome_iff_exists.mp hitY
    obtain ⟨u,hu⟩ := Option.isSome_iff_exists.mp hitT
    let p : Completion s.before := ⟨retryPerm pinned x y,retry_agrees pinned x y _ agrees fresh freeY⟩
    let q : Completion s.before := ⟨retryPerm pinned x t,retry_agrees pinned x t _ agrees fresh freeT⟩
    have alpha := original_alpha k i s.before orig
    have saved := original_leaf k i W s.before orig
    have branch := branch_leaf k i s.before orig
    have preserve (v : Words) : decode (alphaWords (retryPerm pinned x v x)) = (challenges k i pinned).αF := by
      rw [retry_output,withFinal_alpha]; exact alpha
    have distinct : decode (finalWords (retryPerm pinned x y x)) ≠ decode (finalWords (retryPerm pinned x t x)) := by
      rw [retry_output,retry_output,withFinal_words,withFinal_words]; exact Ne.symm sep
    have win := tryAt_pair k A f W w opened s p q r u found unique orig pos same fail cleanY cleanT
      (preserve y) (preserve t) distinct hr hu
    rw [branch y p rfl r.2,branch t q rfl u.2,saved] at win
    rw [pair_value,hr,hu]
    exact le_of_eq (ite_eq_left (show evidence k i W y t (some (pinned x,r,u)) from win)).symm
  next => split <;> norm_num

theorem from_report (A : OracleComp Mixed (Option (Submission k.app seed)))
    (S : ℕ) (budget : MixedBound A S) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    reportsAt k A pinned i x → 0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app seed)),
      let h := s.before
      let probe := CheckpointSavedPair.pair k A x
      let rate := 𝔼 y, if cleanReturn k A x h y then (1:ℝ) else 0
      (RoK.SelectedCheckpoint.inspect x (CheckpointBlockExposure.forward (guarded k A)) []).run
        (RoK.PermQuery.answer pinned) = .found s ∧
      RoK.Agrees pinned h ∧ x ∉ h.map Prod.fst ∧
      (∀ y t, CheckpointPairOracle.Forward (probe y t) ∧
        (probe y t).QueryBound (1 + 2*(S + 34*rowCost k.app seed))) ∧
      rate * (rate - (1+1/2^171)/5^64) ≤ 𝔼 y, 𝔼 t, if CheckpointSavedPair.evidence k i W y t
        ((probe y t).run (RoK.PermQuery.answer pinned)) then (1:ℝ) else 0 := by
  intro io i x report pos same fail
  obtain ⟨key,depth,_,clean,r,returned,idx,U,u,π⟩ := report
  obtain ⟨s,found,old,fresh,unique,site,_⟩ :=
    observed_site k A CheckpointDeployedWorld.world r i key idx U u π depth returned clean
  exact ⟨s,found,old,fresh,fun y t => ⟨CheckpointSavedPair.forward_only k A x y t,
    CheckpointSavedPair.pair_cost k A S budget x y t⟩,
    CheckpointSavedPair.yield k A f W w opened s found old fresh unique site pos same fail⟩
set_option maxRecDepth 5000 in
theorem fixed_vector_challenge {g : File k.app seed} (l r : Leaf)
    (left : Bounded k.app seed g l) (right : Bounded k.app seed g r)
    (same : l.2 = r.2) (live : g.fresh.1 ≠ 0) : l.1 = r.1 := by
  by_contra diff
  have unit := Params.nega64ChallengeSet.isUnit_sub _ left.1 _ right.1 diff
  have eqn := left.2.1.symm.trans ((congrArg _ same).trans right.2.1)
  apply live
  funext j
  have atj := congrFun eqn j
  simp only [Pi.add_apply,Pi.smul_apply,smul_eq_mul] at atj
  have zero : (l.1-r.1) * (g.fresh.1 j).toRq = 0 := by linear_combination atj
  exact RqC.toRq_injective ((unit.mul_right_inj.mp (zero.trans (mul_zero _).symm)).trans RqC.toRq_zero.symm)

private theorem saved_challenge (i : Input k.lane.types) (W : k.lane.types.RunningWitness) :
    RqC.ofRq (savedLeaf k i W).1 = (challenges k i pinned).c := by
  rw [deployed_challenges]
  exact RqC.ofRq_toRq _

private theorem world_witness (i : Input k.lane.types) (q : Equiv.Perm Block) (W : k.lane.types.RunningWitness) :
    liftWitness k (worldLeaf k i q W).2 = W := by
  funext j
  exact RqC.ofRq_toRq _

set_option maxRecDepth 5000 in
theorem fixed_witness_rejected (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (h : Hist Block) (q : Completion h) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    let ch := challenges k i pinned
    atSite k h x i pinned → 0 < i.iteration → f.running.cm = io.2.runningNext.cm → i.fresh.1 ≠ 0 →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    decode (alphaWords (q.val x)) = ch.αF → ¬worldAccepts k i q.val W := by
  intro io i x ch site pos same live fail alpha ok
  have challenges_eq := fixed_vector_challenge k (worldLeaf k i q.val W) (savedLeaf k i W)
    (CheckpointLeaf.bounded k.app seed _ _ ok) (bounded k f W w opened pos same) rfl live
  have selected := world_row k i h q W ok site alpha
  rw [world_witness k i q.val W,challenges_eq,saved_challenge k i W] at selected
  exact CheckpointSavedSite.failed_row k f W w opened.2 pos fail selected

theorem single_return (A : OracleComp Mixed (Option Row)) (f : FoldClaim k.lane.types)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) (s : Site Block (Option Row))
    (q : Completion s.before) (r : Row) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    (inspect x (CheckpointBlockExposure.forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s →
    RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before → atSite k s.before x i pinned →
    0 < i.iteration → f.running.cm = io.2.runningNext.cm → i.fresh.1 ≠ 0 →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    decode (alphaWords (q.val x)) = (challenges k i pinned).αF →
    CheckpointBlockMatch.Clean k.app seed (guarded k A) q.val →
    (tryAt k A x).run (RoK.PermQuery.answer q.val) = some r →
    digestCollision k i (reportedInput k i r) ∨
      (r.2 ≠ W ∧ (CheckpointAdaptiveRow.opens k f.running.cm 16384 r.2 →
        keySolutionWins 17 (2^19) Params.v1.chainMSIS seed
          (CheckpointAdaptiveRow.differenceBytes k (some W) (some r.2)))) := by
  intro io i x found unique site pos same live fail alpha clean hit
  obtain ⟨located,ok⟩ := tryAt_site k A i s x found q r hit clean
  rcases transfer_world k s.before x q i _ unique site located r.2 ok with verified | collision
  · have ne : r.2 ≠ W := fun eq => fixed_witness_rejected k f W w opened s.before q site pos same live fail alpha
        (eq ▸ verified)
    exact .inr ⟨ne,fun op => CheckpointAdaptiveRow.different k _ 16384 (by decide)
      W r.2 (CheckpointAdaptiveRow.saved_opening k f W w opened) op ne.symm⟩
  · exact .inl collision

noncomputable def raw (A : OracleComp Mixed (Option Row)) :=
  CheckpointPairOracle.lower (CheckpointBlockExposure.forward (simulateQ (lower k.app seed) A))

theorem raw_value (A : OracleComp Mixed (Option Row)) (p : Equiv.Perm Block) :
    (raw k A).run p = evalWithAnswerFn (answers p) (simulateQ (lower k.app seed) A) :=
  (CheckpointPairOracle.lower_law p (of_lowered _)).1.trans (CheckpointBlockExposure.forward_run p _)

private theorem before_hit {α : Type} (a b c d : List α) (x : α)
    (eqn : a ++ b = c ++ x::d) (miss : x ∉ a) : ∀ v ∈ a, v ∈ c := by
  induction a generalizing c with
  | nil => simp
  | cons j js ih =>
    cases c with
    | nil =>
      have e := (List.cons.inj eqn).1
      exact False.elim (miss (e ▸ List.mem_cons_self))
    | cons u us =>
      obtain ⟨rfl,tail⟩ := List.cons.inj eqn
      intro v mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih us tail (fun h => miss (List.mem_cons_of_mem _ h)) _ mem)

open CheckpointBlockExposure (forward forwardEntry)

theorem raw_log {α : Type} (p : Equiv.Perm Block) (D : OracleComp PermSpec α) :
    ((CheckpointPairOracle.lower (forward D)).trace p).map forwardEntry =
      (forward D).trace (RoK.PermQuery.answer p) := by
  induction D using OracleComp.inductionOn with
  | pure => rfl
  | query_bind t rest ih => exact congrArg ((Sum.inl t,p t) :: ·) (ih (p t))

private theorem guard_contains_raw (A : OracleComp Mixed (Option Row)) (x : Block) (s : Site Block (Option Row))
    (found : (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s)
    (old : RoK.Agrees pinned s.before) (miss : x ∉ ((raw k A).trace pinned).map Prod.fst) :
    ∀ e ∈ (raw k A).trace pinned, e ∈ s.before := by
  let D := simulateQ (lower k.app seed) A
  let tr := (raw k A).trace pinned
  rw [inspect,ite_eq_right (by simp)] at found
  have log := (CheckpointBlockExposure.located_log pinned (guarded k A) x [] s found pinned old).1
  simp only [List.reverse_nil,List.map_nil,List.nil_append] at log
  unfold guarded CheckpointPermutation.guard at log
  rw [simulateQ_bind,CheckpointBlockWork.forward_bind,RoK.OracleComp.trace_bind,←raw_log] at log
  have absent : forwardEntry (x,pinned x) ∉ tr.map forwardEntry := by
    rintro mem
    obtain ⟨e,he,eq⟩ := List.mem_map.mp mem
    have proj : e.1 = x := Sum.inl.inj (congrArg Prod.fst eq)
    exact miss (List.mem_map.mpr ⟨e,he,proj⟩)
  intro e he
  have seen := before_hit _ _ _ _ (forwardEntry (x,pinned x)) log absent (forwardEntry e)
    (List.mem_map_of_mem he)
  obtain ⟨u,hu,eq⟩ := List.mem_map.mp seen
  have same : u = e := Prod.ext (Sum.inl.inj (congrArg Prod.fst eq)) (congrArg (fun z : RoK.PermQuery Block × Block => z.2) eq)
  exact same ▸ List.mem_reverse.mp hu

private theorem unread_checked (A : OracleComp Mixed (Option Row)) (i : Input k.lane.types)
    (W : k.lane.types.RunningWitness) (s : Site Block (Option Row)) (x : Block) (y : Words)
    (found : (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s)
    (old : RoK.Agrees pinned s.before) (fresh : x ∉ s.before.map Prod.fst)
    (returned : (raw k A).run pinned = some (embeddedFile k i,W))
    (miss : x ∉ ((raw k A).trace pinned).map Prod.fst) (hit : cleanReturn k A x s.before y) :
    worldAccepts k i (retryPerm pinned x y) W := by
  obtain ⟨free,_,success⟩ := hit
  let p := retryPerm pinned x y
  have agrees := retry_agrees pinned x y s.before old fresh free
  have unchanged := (replay_trace (raw k A) pinned p (fun e he =>
    agrees e (guard_contains_raw k A x s found old miss e he))).1
  obtain ⟨r,got⟩ := Option.isSome_iff_exists.mp success
  obtain ⟨ver,_⟩ := (tryAt_return k A x p r).mp got
  obtain ⟨reported,valid⟩ := (CheckpointBlockExposure.verified_row k.app seed p A r).mp ver
  have eq : r = (embeddedFile k i,W) := Option.some.inj
    (reported.symm.trans ((raw_value k A p).symm.trans (unchanged.trans returned)))
  subst r
  exact (HistoryJointOracle.checked_row k.app seed _ _).mpr valid

private theorem preserved_alpha (i : Input k.lane.types) (h : Hist Block) (y : Words) :
    let x := finalInput k.app seed (embeddedFile k i) pinned
    atSite k h x i pinned → decode (alphaWords (retryPerm pinned x y x)) = (challenges k i pinned).αF := by
  intro x site
  rw [retry_output,withFinal_alpha]
  exact original_alpha k i h site

theorem unread_no_return (A : OracleComp Mixed (Option Row)) (f : FoldClaim k.lane.types)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) (s : Site Block (Option Row)) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s →
    atSite k s.before x i pinned → RoK.Agrees pinned s.before → x ∉ s.before.map Prod.fst →
    0 < i.iteration → f.running.cm = io.2.runningNext.cm → i.fresh.1 ≠ 0 →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    (raw k A).run pinned = some (embeddedFile k i,W) → x ∉ ((raw k A).trace pinned).map Prod.fst →
    ∀ y, ¬cleanReturn k A x s.before y := by
  intro io i x found site old fresh pos same live fail returned miss y good
  let q : Completion s.before := ⟨retryPerm pinned x y,retry_agrees pinned x y _ old fresh good.1⟩
  exact fixed_witness_rejected k f W w opened s.before q site pos same live fail (preserved_alpha k i s.before y site)
    (unread_checked k A i W s x y found old fresh returned miss good)

theorem unread_row_rate (A : OracleComp Mixed (Option Row)) (f : FoldClaim k.lane.types)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) (s : Site Block (Option Row)) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := finalInput k.app seed (embeddedFile k i) pinned
    (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s →
    atSite k s.before x i pinned → RoK.Agrees pinned s.before → x ∉ s.before.map Prod.fst →
    0 < i.iteration → CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    (raw k A).run pinned = some (embeddedFile k i,W) → x ∉ ((raw k A).trace pinned).map Prod.fst →
    (𝔼 y : Words, if cleanReturn k A x s.before y then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
  intro io i x found site old fresh pos fail returned miss
  let ch := challenges k i pinned
  let U := output k i ch 0 0
  let b := ch.σ + ch.αF * ch.δ
  let base := part k U i.running.u i.proof.Y0 W
  let slope := part k U 1 i.proof.Y1 0
  let u := base 0 + b * base 1 - i.proof.F 0 * ch.αF
  let v := slope 0 + b * slope 1
  have affine (c) : residual k i ch W ch.αF c = u + c*v := by
    simpa only [smul_zero,add_zero] using along_line k i ch ch.αF c W 0
  have bad := CheckpointSavedSite.failed_row k f W w opened.2 pos fail
  apply le_trans _ (one_root u v ch.c ((affine ch.c) ▸ bad))
  apply Finset.expect_le_expect
  intro y _
  by_cases good : cleanReturn k A x s.before y
  · let q : Completion s.before := ⟨retryPerm pinned x y,retry_agrees pinned x y _ old fresh good.1⟩
    have ok := unread_checked k A i W s x y found old fresh returned miss good
    have row := world_row k i s.before q W ok site (preserved_alpha k i s.before y site)
    rw [world_witness k i q.val W,branch_leaf k i s.before site y q rfl W] at row
    change residual k i ch W ch.αF (RqC.ofRq (decode y).toRq) = 0 at row
    rw [RqC.ofRq_toRq,affine] at row
    rw [ite_eq_left good,ite_eq_left row]
  · rw [ite_eq_right good]; split <;> norm_num

open CheckpointHistoryReplay HistoryChainSoundness CheckpointBlockMatch

theorem reached_unread (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (x y : HashInput k.lane.types) :
    let P := CheckpointClearFileProducer.producer k B
    let root := CheckpointClearHistory.original k P pinned
    let A := CheckpointSavedSite.producer k B limits caps tries bits
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y) →
    x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus →
    (spongePair k.lane x y).domain = .accumulator → Clean k.app seed (guarded k A) pinned →
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
      (s : Site Block (Option Row)),
      let io := (k.app.relation seed).read w
      let i := io.1
      let addr := finalInput k.app seed (embeddedFile k i) pinned
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (inspect addr (CheckpointBlockExposure.forward (guarded k A)) []).run (RoK.PermQuery.answer pinned) = .found s ∧
      (0 < i.iteration →
       CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
       addr ∉ ((raw k A).trace pinned).map Prod.fst →
       (𝔼 v : Words, if cleanReturn k A addr s.before v then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 ∧
       (f.running.cm = io.2.runningNext.cm → i.fresh.1 ≠ 0 → ∀ v, ¬cleanReturn k A addr s.before v)) := by
  intro P root A inv depth hit safe domain clean
  obtain ⟨f,W,w,src,_,returned,report⟩ :=
    CheckpointSavedSite.reached_with_submission k B limits caps tries bits x y inv depth hit safe domain clean
  let i := ((k.app.relation seed).read w).1
  obtain ⟨s,found,old,fresh,_,site,_⟩ := observed_site k A pinned (CheckpointSavedSite.submission k (f,W,w)) i
    report.1 rfl rfl rfl rfl report.2.1 returned clean
  have saved := (raw_value k A pinned).trans returned
  refine ⟨f,W,w,s,src,found,fun pos fail miss => ⟨?_,fun same live => ?_⟩⟩
  · exact unread_row_rate k A f W w src.2.2.2.2.2.2.2.1 s found site old fresh pos fail saved miss
  · exact unread_no_return k A f W w src.2.2.2.2.2.2.2.1 s found site old fresh pos same live fail saved miss

end ProtogaLattice.Exec.IVC.CheckpointSavedPair
