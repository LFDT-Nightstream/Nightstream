import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Tree

/-! # Commitment equations for checked submissions on branch-specific byte oracles -/

namespace ProtogaLattice.Exec.IVC.CheckpointLeaf

open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile HistoryJointOracle
  HistoryByteSubmission HistoryAddressResume CheckpointSupport OracleComp Math Protocols Protocols.IVC
open scoped Matrix
attribute [local irreducible] Params.nega64ChallengeSet
set_option maxRecDepth 4000
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

noncomputable def read (H : Oracle) (r : Submission a seed) : Leaf :=
  let X := LaneReplyFork.withOracle (a.lane seed).xof H
  (RqC.toRq (laneChallenges X (fileStatement a seed r.1) r.1.proof).c,fun j => RqC.toRq (r.2 j))

theorem bounded (H : Oracle) (r : Submission a seed) (ok : evalWithAnswerFn (answer H) (check a seed r) = true) :
    Bounded a seed r.1 (read a seed H r) := by
  let X := a.lane seed
  let hash := LaneReplyFork.withOracle X.xof H
  let ch := laneChallenges hash (fileStatement a seed r.1) r.1.proof
  have yes := (decision_iff a seed r.1 r.2 hash).2 ((checked_row a seed H r).1 ok)
  simp only [decision,Bool.and_eq_true] at yes
  have rel := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mp yes.2
  refine ⟨?_,rel.1.trans ?_,rel.2.1.trans (gamma_bound _)⟩
  · rw [Params.nega64ChallengeSet_C]
    exact toRq_sampleChallenge_mem (by decide) _
  · funext i
    exact (RqC.toRq_add (r.1.running.cm i) (ch.c * r.1.fresh.1 i)).trans
      (congrArg (RqC.toRq (r.1.running.cm i) + ·) (RqC.toRq_mul ch.c (r.1.fresh.1 i)))

theorem shared (f : File a seed) (H : Oracle) (r : Submission a seed) (ok : evalWithAnswerFn (answer H) (check a seed r) = true)
    (key : HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed r.1) :
    Bounded a seed f (read a seed H r) ∨
      (f.running ≠ r.1.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest r.1.running) := by
  have b := bounded a seed H r ok
  obtain ⟨digest,fresh⟩ := HistoryAdaptiveFork.checkpoint_commitments a seed f r.1 key
  by_cases same : f.running = r.1.running
  · left
    exact ⟨b.1,by rw [same,fresh]; exact b.2.1,b.2.2⟩
  · exact Or.inr ⟨same,digest⟩

theorem interpolate_checked (H G : Oracle) (r s : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (check a seed r) = true)
    (accept : evalWithAnswerFn (answer G) (check a seed s) = true)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed s.1)
    (distinct : (read a seed H r).1 ≠ (read a seed G s).1) :
    let l := read a seed H r
    let v := read a seed G s
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map RqC.toRq
    (M *ᵥ w.1 = (fun i => RqC.toRq (r.1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq (r.1.fresh.1 i))) ∨
      (r.1.running ≠ s.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest s.1.running) := by
  intro l v w M
  obtain ⟨mem,eq,_⟩ := bounded a seed H r ok
  rcases shared a seed r.1 G s accept key with b | collision
  · exact Or.inl (interpolate_open _ (Params.nega64ChallengeSet.isUnit_sub _ mem _ b.1 distinct) eq b.2.1)
  · exact Or.inr collision

theorem three_checked (H G K : Oracle) (r s u : Submission a seed)
    (hr : evalWithAnswerFn (answer H) (check a seed r) = true)
    (hs : evalWithAnswerFn (answer G) (check a seed s) = true)
    (hu : evalWithAnswerFn (answer K) (check a seed u) = true)
    (ks : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed s.1)
    (ku : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed u.1) :
    let l := read a seed H r
    let m := read a seed G s
    let v := read a seed K u
    let d := (l.1-m.1) • v.2 + (m.1-v.1) • l.2 + (v.1-l.1) • m.2
    (d = 0 ∨ Relations.IsMSISSolution (negaNorm Q 64) ((a.lane seed).key.map RqC.toRq) Params.v1.chainMSIS d) ∨
      ∃ g ∈ [s.1.running,u.1.running], r.1.running ≠ g ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest g := by
  intro l m v d
  have bl := bounded a seed H r hr
  rcases shared a seed r.1 G s hs ks with bm | collision
  · rcases shared a seed r.1 K u hu ku with bv | collision
    · left
      refine (three_openings Params.nega64ChallengeSet ((a.lane seed).key.map RqC.toRq) 16384 bl.1 bm.1 bv.1
        bl.2.1 bm.2.1 bv.2.1 bl.2.2 bm.2.2 bv.2.2).imp_right ?_
      exact fun h => ⟨h.1,h.2.1,h.2.2.trans radius⟩
    · exact Or.inr ⟨_,by simp,collision⟩
  · exact Or.inr ⟨_,by simp,collision⟩

end ProtogaLattice.Exec.IVC.CheckpointLeaf
