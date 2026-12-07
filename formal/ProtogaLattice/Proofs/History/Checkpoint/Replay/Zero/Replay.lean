import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Fresh
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.Residual

/-! # Saved witnesses returned at the zero commitment's initial query -/

namespace ProtogaLattice.Exec.IVC.CheckpointZeroReplay
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointPermutation CheckpointEmbeddedSite CheckpointInitialBlock CheckpointBlockExposure CheckpointSavedPair
  CheckpointRepeatedOpening CheckpointBlockMatch RoK.SelectedCheckpoint RoK.PermQuery OracleComp OracleSpec
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))

noncomputable def zeroCandidate (r : Row) : WitnessPair := (fun j => (r.2 j).toRq,0)

def evidence (r t : Row) : Prop :=
  CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = true ∨
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (CheckpointAdaptiveRow.differenceBytes k (some r.2) (some t.2))

def usable (p : Equiv.Perm Block) (r : Row) : Prop :=
  (raw k A).run p = some r ∧ r.1.folds < 64 ∧ Clean k.app seed (guarded k A) p ∧
    r.1.fresh.1 = 0 ∧ CheckpointAdaptiveRow.opens k r.1.running.cm 16384 r.2

theorem transfer_bound (p q : Equiv.Perm Block) (r t : Row) (one : usable k A p r) (two : usable k A q t)
    (s : Site Block (Option Row))
    (found : (inspect (rawInput k.app seed r.1 p) (forward (guarded k A)) []).run (answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput k.app seed r.1 p = rawInput k.app seed t.1 q)
    (fixed : rawInput k.app seed r.1 q = rawInput k.app seed t.1 q) :
    evidence k r t ∨ (fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∧ r.2 = t.2) ∧
      passes k t.1 (zeroCandidate k t) q = passes k r.1 (zeroCandidate k r) q := by
  obtain ⟨_,stmt | dig⟩ := returned_statement k.app seed A p q r t s
    ((raw_value k A p).symm.trans one.1) ((raw_value k A q).symm.trans two.1)
    one.2.2.1 two.2.2.1 one.2.1 two.2.1 found agree same
  swap
  · exact .inl (.inl (CheckpointReplayMatch.checked_digest k.app seed r.1 t.1 dig))
  have acc : r.1.running = t.1.running := congrArg (fun z => z.acc) stmt
  by_cases eq : r.2 = t.2
  swap
  · exact .inl (.inr (CheckpointAdaptiveRow.different k _ 16384 (by decide) r.2 t.2 one.2.2.2.2
      (acc ▸ two.2.2.2.2) eq))
  refine .inr ⟨⟨stmt,eq⟩,?_⟩
  have pub : r.1.fresh.2 = t.1.fresh.2 := congrArg (fun z => z.state) stmt
  obtain ⟨a,b,c⟩ := file_challenges k.app seed r.1 q
  obtain ⟨a',b',c'⟩ := file_challenges k.app seed t.1 q
  rw [fixed] at a b c
  let uv := zeroCandidate k t
  have pair : zeroCandidate k r = uv := by simp only [uv,zeroCandidate,eq]
  have ccs : CheckpointPairValidity.freshCCS k.app seed r.1 uv = CheckpointPairValidity.freshCCS k.app seed t.1 uv := by
    funext j
    simp only [CheckpointPairValidity.freshCCS,pub]
  have run : CheckpointPairValidity.running k.app seed r.1 uv = CheckpointPairValidity.running k.app seed t.1 uv := by
    funext j
    simp only [CheckpointPairValidity.running,acc]
  change passes k t.1 uv q = _
  simp only [pair,passes,a,b,c,a',b',c',CheckpointRealInitial.residual,ccs,run]

theorem transfer (p q : Equiv.Perm Block) (r t : Row) (one : usable k A p r) (two : usable k A q t)
    (s : Site Block (Option Row))
    (found : (inspect (rawInput k.app seed r.1 p) (forward (guarded k A)) []).run (answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput k.app seed r.1 p = rawInput k.app seed t.1 q)
    (fixed : rawInput k.app seed r.1 q = rawInput k.app seed t.1 q) :
    evidence k r t ∨ passes k t.1 (zeroCandidate k t) q = passes k r.1 (zeroCandidate k r) q :=
  (transfer_bound k A p q r t one two s found agree same fixed).imp_right And.right

def returnsAt (x : Block) (q : Equiv.Perm Block) (t : Row) : Prop :=
  usable k A q t ∧ rawInput k.app seed t.1 q = x

def explained (r t : Row) (q : Equiv.Perm Block) : Prop :=
  evidence k r t ∨ CheckpointScanResidual.Failure k t.1 (zeroCandidate k t) q

def ReplayBound (p : Equiv.Perm Block) (r : Row) : Prop :=
    let x := rawInput k.app seed r.1 p
    ∃ s : Site Block (Option Row),
      (inspect x (forward (guarded k A)) []).run (answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.before.length + 6 ≤ Params.v1Modulus^12 →
        (𝔼 q : CheckpointInitialAverage.Worlds s.before,
          if ¬∃ t, returnsAt k A x q.val t ∧ explained k r t q.val then (1:ℝ) else 0) ≤
        (𝔼 q : CheckpointInitialAverage.Worlds s.before,
          if ¬∃ t, returnsAt k A x q.val t then (1:ℝ) else 0) +
        (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss s.before.length))

theorem replay_loss (p : Equiv.Perm Block) (r : Row) (original : usable k A p r) : ReplayBound k A p r := by
  unfold ReplayBound
  intro x
  obtain ⟨s,found,old,fresh,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed) (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r
    ((raw_value k A p).symm.trans original.1) original.2.2.1
  refine ⟨s,found,old,fresh,fun room => ?_⟩
  have law := CheckpointZeroFresh.completion_rate k r s.before x ⟨p,old⟩ fresh
    (fun q => (stable q.val q.property).1) room
  apply le_trans _ (add_le_add (le_refl _) law)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro q _
  have pos : 0 ≤ passes k r.1 (zeroCandidate k r) q.val := by
    dsimp only [passes]
    split <;> norm_num
  by_cases hit : ∃ t, returnsAt k A x q.val t
  · rw [ite_eq_right (not_not_intro hit),zero_add]
    obtain ⟨t,got,atX⟩ := hit
    by_cases yes : ∃ u, returnsAt k A x q.val u ∧ explained k r u q.val
    · exact (ite_eq_right (not_not_intro yes)) ▸ pos
    rw [ite_eq_left yes]
    have no := fun h => yes ⟨t,⟨got,atX⟩,h⟩
    have eq := (transfer k A p q.val r t original got s found q.property atX.symm
      ((stable q.val q.property).1.trans atX.symm)).resolve_left (fun e => no (Or.inl e))
    have passed : passes k t.1 (zeroCandidate k t) q.val = 1 := by
      by_contra miss
      exact no (Or.inr (CheckpointScanResidual.obstruction k t.1 (zeroCandidate k t) q.val miss))
    exact le_of_eq (passed.symm.trans eq)
  · rw [ite_eq_left hit]
    change 0 ≤ passes k r.1 (fun j => (r.2 j).toRq,0) q.val at pos
    split <;> linarith

open CheckpointSavedSite CheckpointHistoryReplay HistoryChainSoundness CheckpointPrefixProjection in
set_option maxRecDepth 4000 in
theorem reached (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (x y : HashInput k.lane.types) :
    let P := CheckpointClearFileProducer.producer k B
    let H := CheckpointDeployedWorld.world
    let root := CheckpointClearHistory.original k P H
    let producer := CheckpointSavedSite.producer k B limits caps tries bits
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    evalWithAnswerFn (answers H) (simulateQ (lower k.app seed) (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y) →
    (spongePair k.lane x y).domain = .accumulator → 2 ≤ x.iteration → x.running.cm = y.running.cm →
    Clean k.app seed (guarded k producer) H →
    ∃ f W w, CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (((k.app.relation seed).read w).1.fresh.1 = 0 → ReplayBound k producer H (submission k (f,W,w))) := by
  intro P H root producer inv depth hit domain later same clean
  have safe := reachedCounterSafe k.app seed root (depth.trans_lt (by decide : 64 < Params.v1Modulus))
    (CheckpointCheckedHistory.returned_from k limits caps tries P inv bits _ hit).2
  obtain ⟨f,W,w,src,op,got,site⟩ := reached_with_submission k B limits caps tries bits x y inv depth hit safe domain clean
  refine ⟨f,W,w,src,fun zero => ?_⟩
  apply replay_loss
  let io := (k.app.relation seed).read w
  let r := submission k (f,W,w)
  have next := congrArg (fun h : HashInput k.lane.types => h.running.cm) src.2.2.2.2.2.2.2.2.1
  change y.running.cm = io.2.runningNext.cm at next
  have prior : f.running.cm = io.2.runningNext.cm := src.2.2.2.2.1 ▸ same.trans next
  have extracted := src.2.2.2.2.2.2.2.1
  have pos := (CheckpointInnerPrefix.restart k root x y f W w src safe domain later).1
  have leaf := CheckpointSavedLine.bounded k f W w extracted pos prior
  have eqn := leaf.2.1
  have vanishes : (fun j => (RqC.toRq (r.1.fresh.1 j))) = 0 := by
    funext j
    change RqC.toRq (io.1.fresh.1 j) = 0
    rw [zero]
    exact RqC.toRq_zero
  change _ = (fun j => (r.1.running.cm j).toRq) + _ • (fun j => (r.1.fresh.1 j).toRq) at eqn
  rw [vanishes,smul_zero,add_zero] at eqn
  refine ⟨(raw_value k producer H).trans got,site.2.1,clean,zero,?_,op.2⟩
  funext j
  apply RqC.toRq_injective
  rw [←RqC.commit_eq_mulVec,RqC.toRq_commit]
  exact congrFun eqn j

end ProtogaLattice.Exec.IVC.CheckpointZeroReplay
