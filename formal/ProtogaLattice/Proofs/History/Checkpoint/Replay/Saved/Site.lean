import ProtogaLattice.Proofs.History.Checkpoint.Replay.EmbeddedSite

/-! # Locating the saved predecessor from a reached accumulator collision -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedSite
open Math Protocols.IVC AdaptiveFoldGame LaneCost CheckpointHistoryReplay CheckpointPermutation
  CheckpointEmbeddedSite CheckpointPrefixProjection CheckpointBlockMatch HistoryChainSoundness
  OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "P" => CheckpointClearFileProducer.producer k B
local notation "root" => CheckpointClearHistory.original k P pinned
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts

def submission (saved : CheckpointSavedOpening.Saved k) : HistoryAdaptiveFork.ChosenFile.Submission k.app seed :=
  (embeddedFile k (((k.app.relation seed).read saved.2.2).1),saved.2.1)

noncomputable def producer (bits : coins) :=
  (fun frame => frame.2.map (submission k)) <$> CheckpointSavedOpening.run k schedule cap attempts P bits

theorem calls (bits : coins) (S : ℕ) (bound : CheckpointBlockWork.MixedBound B S) :
    CheckpointBlockWork.MixedBound (producer k B schedule cap attempts bits)
      (S + ∑ j ∈ Finset.range 64, attempts j * cap j) :=
  (CheckpointVerifierBudget.mapBudget ..).2 (CheckpointSavedOpening.calls k schedule cap attempts P bits S
    (CheckpointClearFileProducer.budget k B S bound))

open scoped Classical in
open CheckpointBlockWork CheckpointVerifierBudget in
theorem guard_cost (bits : coins) (S : ℕ) (bound : MixedBound B S) :
    let N := S + ∑ j ∈ Finset.range 64, attempts j * cap j
    let cost := N + 2 * rowCost k.app seed
    let G := CheckpointBlockExposure.forward (guarded k (producer k B schedule cap attempts bits))
    G.QueryBound cost ∧ (cost ≤ Params.v1Modulus^12 →
      ((Finset.univ.filter (fun p : Equiv.Perm Block => RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag k.app seed)})
        [] (G.trace (RoK.PermQuery.answer p)))).card : ℚ) / (Fintype.card Block).factorial ≤
        ((cost^2 + cost : ℕ) : ℚ) / (Params.v1Modulus^4-1 : ℕ)) := by
  intro N cost G
  have metered := mixed_bound k.app seed _ cost
    (guard_budget k.app seed _ N (calls k B schedule cap attempts bits S bound))
  exact ⟨metered,CheckpointBlockCoverage.capacity_loss (tag k.app seed) G cost metered⟩

theorem failed_row (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : (k.app.relation seed).fresh f.fresh w) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let ch := challenges k i pinned
    0 < i.iteration → CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
      CheckpointPrefixProjection.residual k i ch W ch.αF ch.c ≠ 0 := by
  intro io i ch pos failed
  have step := (ReachableTerminal.circuit k.app seed f.fresh w opened).1
  change k.lane.scheme.Transition io.1 io.2 at step
  obtain ⟨zero,_,_⟩ | ⟨_,_,verify⟩ := step.2.2.2
  · exact (pos.ne' zero).elim
  have computed := ((k.lane.scheme_verify_eq_some_iff_holds (by decide) ..).mp verify).2.2
  have current : ch = laneChallenges k.lane.xof (CheckpointPrefixRow.transcript k i) i.proof := by
    simp only [ch,challenges,CheckpointDeployedWorld.oracle,laneChallenges,LaneReplyFork.withOracle_reads]
    rfl
  have same : output k i ch ch.αF ch.c = io.2.runningNext := by
    rw [current]
    exact computed.symm
  simpa only [CheckpointPrefixProjection.residual,same,sub_ne_zero] using failed

theorem reached_with_submission (bits : coins) (x y : HashInput k.lane.types)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k schedule cap attempts P bits)) = some (.collision x y))
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator)
    (clean : Clean k.app seed (guarded k (producer k B schedule cap attempts bits)) pinned) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let i := ((k.app.relation seed).read w).1
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      CheckpointAdaptiveRow.opens k x.running.cm 16384 W ∧
      evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed) (producer k B schedule cap attempts bits)) =
        some (submission k (f,W,w)) ∧
      reportsAt k (producer k B schedule cap attempts bits) pinned i
        (CheckpointFinalBlock.finalInput k.app seed (embeddedFile k i) pinned) := by
  obtain ⟨f,W,w,saved,src⟩ := CheckpointSavedOpening.captured k schedule cap attempts B inv bits x y hit
  have returned : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed) (producer k B schedule cap attempts bits)) =
      some (submission k (f,W,w)) := by
    rw [(mixed k.app seed pinned _).1,producer,evalWithAnswerFn_map]
    simp only [saved,Option.map_some]
  refine ⟨f,W,w,src,?_,returned,?_⟩
  · rw [src.2.2.2.2.1]
    exact CheckpointAdaptiveRow.saved_opening k f W w src.2.2.2.2.2.2.2.1
  · let i := ((k.app.relation seed).read w).1
    have eq : k.lane.stateElems x = k.lane.stateElems y := by
      by_contra ne
      rw [spongePair,ite_eq_right ne] at domain
      cases domain
    obtain ⟨keys,counts,_,_,_⟩ := k.lane.stateElems_eq safe.1 safe.2 eq
    rw [src.2.2.2.2.2.2.2.2.1] at keys counts
    change x.key = i.key at keys
    change x.iteration = i.iteration + 1 at counts
    have small : x.iteration ≤ 64 := src.2.1.trans depth
    refine ⟨keys.symm.trans src.2.2.1,show i.iteration-1 < 64 by omega,rfl,clean,
      submission k (f,W,w),returned,rfl,rfl,rfl,rfl⟩

theorem reached (bits : coins) (x y : HashInput k.lane.types)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (hit : evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k schedule cap attempts P bits)) = some (.collision x y))
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator)
    (clean : Clean k.app seed (guarded k (producer k B schedule cap attempts bits)) pinned) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let i := ((k.app.relation seed).read w).1
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      CheckpointAdaptiveRow.opens k x.running.cm 16384 W ∧
      reportsAt k (producer k B schedule cap attempts bits) pinned i
        (CheckpointFinalBlock.finalInput k.app seed (embeddedFile k i) pinned) := by
  obtain ⟨f,W,w,src,bound,_,report⟩ :=
    reached_with_submission k B schedule cap attempts bits x y inv depth hit safe domain clean
  exact ⟨f,W,w,src,bound,report⟩

end ProtogaLattice.Exec.IVC.CheckpointSavedSite
