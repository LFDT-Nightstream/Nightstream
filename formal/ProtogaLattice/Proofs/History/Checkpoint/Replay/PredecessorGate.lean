import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Root
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RejectedBytes

/-! # The deployed child verification gate at a rejected predecessor -/

namespace ProtogaLattice.Exec.IVC.CheckpointPredecessorGate
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointBlockLeaf CheckpointBlockExposure CheckpointPermutation
  CheckpointSavedPair CheckpointPrefixProjection CheckpointEmbeddedSite CheckpointRoundCausal OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))

theorem verified_iff_predecessor (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : (k.app.relation seed).fresh f.fresh w) :
    let io := (k.app.relation seed).read w
    let u := CheckpointSavedSite.submission k (f,W,w)
    io.1.key = k.lane.scheme.key → 0 < io.1.iteration → (raw k A).run pinned = some u →
    ((raw k (verified k.app seed A)).run pinned = some u ↔
      k.lane.scheme.Accepts (k.app.relation seed).running (CheckpointInnerPrefix.predecessor k W w)) := by
  intro io u key pos rawHit
  have step := (ReachableTerminal.circuit k.app seed f.fresh w opened).1
  change k.lane.scheme.Transition io.1 io.2 at step
  obtain ⟨zero,_,_⟩ | ⟨_,hash,verify⟩ := step.2.2.2
  · exact (pos.ne' zero).elim
  rw [key] at verify
  have fs := (k.lane.scheme_verify_eq_some_iff ..).1 verify
  have count : io.1.iteration-1+1 = io.1.iteration := by omega
  rw [raw_value] at rawHit ⊢
  have law := (verified_row k.app seed pinned A u).trans (and_iff_right rawHit)
  refine law.trans ((HistoryJointOracle.checked_row k.app seed (leafOracle k.app seed pinned) u).symm.trans ?_)
  rw [CheckpointDeployedWorld.oracle,
    HistoryJointOracle.check,evalWithAnswerFn_map,HistoryChallengeSchedule.run_eq,HistoryJointOracle.decision_iff]
  constructor
  · rintro ⟨out,checked,valid⟩
    have same := Option.some.inj (fs.symm.trans checked)
    rw [←same] at valid
    change (k.app.relation seed).running (io.1.iteration-1+1) io.2.runningNext W at valid
    rw [count] at valid
    refine ⟨pos,?_,io.2.runningNext,verify,valid⟩
    change k.lane.scheme.out io.1.fresh = k.lane.scheme.hash ⟨k.lane.scheme.key,io.1.iteration,io.1.z0,io.1.zi,io.1.running⟩
    simpa only [Input.prior,key] using hash
  · rintro ⟨_,_,V,got,valid⟩
    cases Option.some.inj (verify.symm.trans got)
    refine ⟨_,fs,?_⟩
    change (k.app.relation seed).running (io.1.iteration-1+1) io.2.runningNext W
    rw [count]
    exact valid

open Kind14History CheckpointHistoryReplay CheckpointFailedPrediction CheckpointPrefixProducer
  CheckpointChosenApplication HistoryChainSoundness OracleSpec

theorem rejected_empty (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (z : Seed) (attack : Raw)
    (v : Kind14Arguments.Arguments) (s : Kind14History.Submission) (bits : CheckpointCheckedSeeded.Coins limits tries) :
    let k := s.key z
    let B := replay attack v
    let P := CheckpointClearFileProducer.producer k B
    let source := CheckpointSavedRoot.producer k B limits caps tries bits
    let root := CheckpointClearHistory.original k P pinned
    let child := CheckpointPrefixDescent.child limits caps tries z attack bits
    Kind14Arguments.encoding.decode (attack.run pinned) = some v → v.check = some s →
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    ∀ x y : HashInput k.lane.types, evalWithAnswerFn (answers pinned) (simulateQ (lower k.app (List.ofFn k.seed))
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y) →
    (spongePair k.lane x y).domain = .accumulator → 2 ≤ x.iteration →
    ¬CheckpointInnerPrefix.eligible z (child.run pinned) → (raw k (verified k.app (List.ofFn k.seed) source)).run pinned = none := by
  intro k B P source root child read checked inv depth x y hit domain later reject
  obtain ⟨ended,f,W,w,saved,src⟩ := CheckpointSavedOpening.captured_at k limits caps tries B inv bits x y hit
  let u := CheckpointSavedSite.submission k (f,W,w)
  let io := (k.app.relation (List.ofFn k.seed)).read w
  have safe := reachedCounterSafe k.app (List.ofFn k.seed) root (depth.trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from k limits caps tries P inv bits _ hit).2
  obtain ⟨pos,smaller,_⟩ := CheckpointInnerPrefix.restart k root x y f W w src safe domain later
  have states : k.lane.stateElems x = k.lane.stateElems y := by
    by_contra ne
    rw [spongePair,ite_eq_right ne] at domain
    cases domain
  have keys := (k.lane.stateElems_eq safe.1 safe.2 states).1
  rw [src.2.2.2.2.2.2.2.2.1] at keys
  have key : io.1.key = k.lane.scheme.key := keys.symm.trans src.2.2.1
  cases ret : (raw k (verified k.app (List.ofFn k.seed) source)).run pinned with
  | none => rfl
  | some r =>
    rw [raw_value] at ret
    have original := ((verified_row k.app (List.ofFn k.seed) pinned source r).1 ret).1
    have rawHit := (raw_value k source pinned).trans original
    have orig := ((CheckpointSavedRoot.returned k B limits caps tries pinned bits r).1 rawHit).1
    rw [raw_value,(mixed k.app (List.ofFn k.seed) pinned _).1,CheckpointSavedSite.producer,evalWithAnswerFn_map,saved] at orig
    cases Option.some.inj orig
    have accepted := (verified_iff_predecessor k source f W w src.2.2.2.2.2.2.2.1.2 key pos rawHit).1
      ((raw_value ..).trans ret)
    have output := emit_saved limits caps tries z attack bits v s read checked x y f W w encode ended saved later
    have bytes := (CheckpointPrefixDescent.child_value limits caps tries z attack bits).trans
      (congrArg (fun o => o.getD []) output)
    have extent := resume_supported limits caps tries z attack v s bits
    dsimp only at extent
    rw [resume_value limits caps tries z attack v s bits read] at extent
    have live := CheckpointReplaySupport.mask_eq k W (extent f W w saved).1
    have size := smaller.le.trans depth
    apply False.elim
    apply reject
    change CheckpointInnerPrefix.eligible z ((CheckpointPrefixDescent.child limits caps tries z attack bits).run pinned)
    rw [bytes]
    exact ⟨CheckpointCollisionPrefix.submission k io.1 W,CheckpointInnerPrefix.predecessor k W w,
      CheckpointCollisionPrefix.decode v s _ checked rfl,CheckpointInnerPrefix.read_predecessor k W w live (size.trans_lt (by decide)),size,accepted⟩

end ProtogaLattice.Exec.IVC.CheckpointPredecessorGate
