import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Chain
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Opening
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Collision
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Report

/-! # The original predecessor opening and its deployed accumulator digest report -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalPredecessor
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryChainSoundness CheckpointInnerPrefix CheckpointPhysicalReport
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem same_state_elements (k : KeyInput) (x y : HashInput k.lane.types)
    (domain : (spongePair k.lane x y).domain = .accumulator) : k.lane.stateElems x = k.lane.stateElems y := by
  by_contra no
  rw [spongePair,ite_eq_right no] at domain
  cases domain

private theorem checked_digest (k : KeyInput) (x y : HashInput k.lane.types)
    (dig : Duplex.elemsOfBytes (q := Params.v1Modulus) (k.lane.xof.digest x.running) =
      Duplex.elemsOfBytes (k.lane.xof.digest y.running)) (different : x.running ≠ y.running) :
    checkBytes k.app (List.ofFn k.seed) (encode (.digest x.running y.running)) = true := by
  rw [checkBytes_encode,digest_iff]
  refine ⟨different,?_⟩
  change Duplex.elemsOfBytes (q := Params.v1Modulus) ((k.app.lane (List.ofFn k.seed)).xof.digest x.running) =
    Duplex.elemsOfBytes ((k.app.lane (List.ofFn k.seed)).xof.digest y.running) at dig
  simp only [digest_deployed,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)] at dig
  rw [digest_deployed,digest_deployed,dig]

theorem accepted_or_digest (k : KeyInput)
    (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration) :
    k.lane.scheme.Accepts (k.app.relation (List.ofFn k.seed)).running (predecessor k W w) ∨
    checkBytes k.app (List.ofFn k.seed) (encode (.digest x.running y.running)) = true := by
  have states := same_state_elements k x y domain
  obtain ⟨_,_,_,_,dig⟩ := k.lane.stateElems_eq safe.1 safe.2 states
  have restartLaw := restart k root x y f W w source safe domain later
  obtain ⟨_,_,_,_,run,_,_,opened,_,_⟩ := source
  by_cases same : x.running = y.running
  · left
    apply restartLaw.2.2.mp
    refine ⟨congrArg _ same,?_⟩
    have row := opened.1
    change laneDecide _ _ _ _ _ _ f.running W = true at row
    simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab] at row
    rw [←same,run]
    exact row.1.2
  · exact .inr (checked_digest k x y dig same)


set_option maxRecDepth 8192 in
theorem file_iff (k : KeyInput)
    (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (depth : root.steps ≤ 64) (live : CheckpointCollisionPrefix.liveWitness k W = W) :
    let inp := ((k.app.relation (List.ofFn k.seed)).read w).1
    let s := CheckpointCollisionPrefix.submission k inp W
    Kind14Verifier.verifyV1 k s.steps s.start s.finish s.file = some () ↔
      x.running.cm = y.running.cm ∧ rowSum k y.running W = y.running.e ∧
      ∀ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val → RqC.infNorm (W j) ≤ inp.iteration * 128 := by
  intro inp s
  have states := same_state_elements k x y domain
  obtain ⟨keys,counts,_,_,_⟩ := k.lane.stateElems_eq safe.1 safe.2 states
  obtain ⟨_,within,fixed,_,run,_,_,opened,next,_⟩ := source
  let out := ((k.app.relation (List.ofFn k.seed)).read w).2
  rw [next] at keys counts
  change x.key = inp.key at keys
  change x.iteration = inp.iteration+1 at counts
  have cap : inp.iteration ≤ 64 := by omega
  have step := (ReachableTerminal.circuit k.app (List.ofFn k.seed) f.fresh w opened.2).1
  change k.lane.scheme.Transition inp out at step
  have pos : 0 < inp.iteration := by omega
  have key := keys.symm.trans fixed
  have file := CheckpointCollisionPrefix.file_check k inp out W pos (by omega) key step
  have outEq := congrArg (fun h : HashInput k.lane.types => h.running) next
  change y.running = out.runningNext at outEq
  have valid := opened.1
  change laneDecide _ _ _ _ _ _ f.running W = true at valid
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab] at valid
  have cm := valid.1.1
  rw [←run] at cm
  change k.lane.key.mulVec W = x.running.cm at cm
  apply file.trans
  rw [←outEq]
  classical
  rw [←not_iff_not, CheckpointPrefixOpening.rejected_iff k inp.iteration y.running W cap]
  simp only [CheckpointPrefixOpening.fails, CheckpointPrefixOpening.rowSum, live, cm,
    not_and_or, not_forall, exists_prop, Nat.not_le]

theorem strict_or_evidence (k : KeyInput)
    (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (depth : root.steps ≤ 64) (live : CheckpointCollisionPrefix.liveWitness k W = W) :
    let inp := ((k.app.relation (List.ofFn k.seed)).read w).1
    let s := CheckpointCollisionPrefix.submission k inp W
    Kind14Verifier.verifyV1 k s.steps s.start s.finish s.file = some () ∨
      checkBytes k.app (List.ofFn k.seed) (encode (.digest x.running y.running)) = true ∨
      (k.lane.scheme.Accepts (k.app.relation (List.ofFn k.seed)).running (predecessor k W w) ∧
       ∃ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val ∧ inp.iteration * 128 < RqC.infNorm (W j)) := by
  classical
  intro inp s
  obtain accepted | collision := accepted_or_digest k root x y f W w source safe domain later
  · have restart := (restart k root x y f W w source safe domain later).2.2.mpr accepted
    by_cases small : ∀ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val → RqC.infNorm (W j) ≤ inp.iteration * 128
    · exact .inl ((file_iff k root x y f W w source safe domain later depth live).mpr ⟨restart.1,restart.2,small⟩)
    · push Not at small
      exact .inr (.inr ⟨accepted,small⟩)
  · exact .inr (.inl collision)

open AdaptiveFoldGame Kind14History CheckpointHistoryReplay CheckpointPermutation CheckpointInnerPrefix
open CheckpointChosenApplication (Raw)
open CheckpointCollisionPrefix (liveWitness)

theorem emitted_restart (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (z : Seed)
    (A : Raw) (bits : CheckpointCheckedSeeded.Coins schedule attempts)
    (parent : ready z (A.run CheckpointDeployedWorld.world))
    (hit : CheckpointRestartChain.accumulator schedule cap attempts z A bits) :
    let bytes := (CheckpointPrefixDescent.child schedule cap attempts z A bits).run CheckpointDeployedWorld.world
    ∃ (s child : Submission) (v : Kind14Arguments.Arguments) (x y : HashInput (s.key z).lane.types)
      (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness),
      Kind14Arguments.decode (A.run CheckpointDeployedWorld.world) = some s ∧
      Kind14Arguments.decode bytes = some child ∧ bytes = CheckpointPrefixProducer.encode (s.key z) v W w ∧
      evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower s.app (List.ofFn z))
        (CheckpointCheckedHistory.run (s.key z) schedule cap attempts
          (CheckpointClearFileProducer.producer (s.key z) (CheckpointChosenApplication.replay A v)) bits)) = some (.collision x y) ∧
      child.steps.toNat < s.steps.toNat ∧
      (ready z bytes ↔ x.running.cm = y.running.cm ∧ rowSum (s.key z) y.running W = y.running.e) ∧
      (ready z bytes ∧ ¬Kind14Work.falseFile (List.ofFn z) bytes ↔
        ready z bytes ∧ ∃ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth (s.key z)).val ∧
          child.steps.toNat * 128 < RqC.infNorm (W j)) := by
  intro bytes
  obtain ⟨bs,s,ch,v,x,y,f,W,w,emit,header,decoded,_,_,returned,run,opened,encoded,_,mask,eligibility,_,_,short,noRun,file⟩ :=
    CheckpointPrefixProducer.emitted_inner schedule cap attempts z A bits parent hit
  have output : bytes = bs := (CheckpointPrefixDescent.child_value schedule cap attempts z A bits).trans
    (congrArg (fun o => o.getD []) emit)
  rw [output]
  have eqReady : ready z bs ↔ eligible z bs := by
    constructor
    · rintro ⟨r,c,h,read,depth,yes,_⟩
      exact ⟨r,c,h,read,depth,yes⟩
    · rintro ⟨r,c,h,read,depth,yes⟩
      cases Option.some.inj (decoded.symm.trans h)
      exact ⟨_,c,h,read,depth,yes,noRun⟩
  have criterion := eqReady.trans eligibility.symm
  refine ⟨s,ch,v,x,y,W,w,header,decoded,encoded,returned,short,criterion,?_⟩
  obtain ⟨s₀,c,h₀,read₀,depth,_,_⟩ := parent
  cases Option.some.inj (header.symm.trans h₀)
  have count := (Kind14History.read_iff s z c).mp read₀
  have bound : ch.steps.toNat ≤ 64 := short.le.trans (count.1 ▸ depth)
  have valid := opened.1
  change laneDecide _ _ _ _ _ _ f.running W = true at valid
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab] at valid
  have cm := valid.1.1
  rw [run] at cm
  change (s.key z).lane.key.mulVec W = x.running.cm at cm
  have reject := not_congr file
  rw [CheckpointPrefixOpening.rejected_iff _ _ _ _ bound] at reject
  unfold CheckpointPrefixOpening.fails at reject
  rw [mask.1,cm] at reject
  constructor
  · rintro ⟨yes,bad⟩
    exact ⟨yes,((reject.mp bad).resolve_left (not_not_intro (criterion.mp yes).1)).resolve_left
      (not_not_intro (criterion.mp yes).2)⟩
  · rintro ⟨yes,big⟩
    exact ⟨yes,reject.mpr (.inr (.inr big))⟩

end ProtogaLattice.Exec.IVC.CheckpointOriginalPredecessor
