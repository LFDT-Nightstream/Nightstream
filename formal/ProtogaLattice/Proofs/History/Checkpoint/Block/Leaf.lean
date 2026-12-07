import ProtogaLattice.Proofs.History.Checkpoint.Block.Match

/-! # Interpolating the commitments of a file replayed at its first primitive checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockLeaf
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure OracleComp OracleSpec
open HistoryJointOracle HistoryAddressResume CheckpointSupport Math Protocols Protocols.IVC
open scoped Matrix

variable (a : Application) (seed : List UInt8)

noncomputable def leafOracle (p : Equiv.Perm Block) := Duplex.oracle ⟨p⟩ (tag a seed)
noncomputable def fileOutput (p : Equiv.Perm Block) (f : File a seed) := p (finalInput a seed f p)

theorem leaf_challenge (p : Equiv.Perm Block) (r : Submission a seed) :
    (CheckpointLeaf.read a seed (leafOracle a seed p) r).1 =
      RqC.toRq (CheckpointFinalEntry.decode (finalWords (fileOutput a seed p r.1))) :=
  congrArg RqC.toRq (file_challenges p a seed r.1).2

theorem verified_check (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed)
    (got : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r) :
    evalWithAnswerFn (answer (leafOracle a seed p)) (check a seed r) = true :=
  (checked_row a seed _ r).2 ((verified_row a seed p A r).1 got).2

theorem interpolate_pair (p q : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r t : Submission a seed)
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed t.1)
    (distinct : CheckpointFinalEntry.decode (finalWords (fileOutput a seed p r.1)) ≠
      CheckpointFinalEntry.decode (finalWords (fileOutput a seed q t.1))) :
    let l := CheckpointLeaf.read a seed (leafOracle a seed p) r
    let v := CheckpointLeaf.read a seed (leafOracle a seed q) t
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map RqC.toRq
    (Bounded a seed r.1 l ∧ Bounded a seed r.1 v ∧
      M *ᵥ w.1 = (fun i => RqC.toRq (r.1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq (r.1.fresh.1 i))) ∨
      (r.1.running ≠ t.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest t.1.running) := by
  intro l v w M
  have hr := verified_check a seed p A r one
  have ht := verified_check a seed q A t two
  have different : l.1 ≠ v.1 := by
    rw [show l.1 = _ from leaf_challenge a seed p r,show v.1 = _ from leaf_challenge a seed q t]
    exact fun eq => distinct (RqC.toRq_injective eq)
  rcases CheckpointLeaf.interpolate_checked a seed _ _ r t hr ht key different with op | collision
  · rcases CheckpointLeaf.shared a seed r.1 _ t ht key with bound | collision
    · exact Or.inl ⟨CheckpointLeaf.bounded a seed _ r hr,bound,op⟩
    · exact Or.inr collision
  · exact Or.inr collision

theorem same_alpha (p q : Equiv.Perm Block) (f g : File a seed) (y : Words)
    (retry : fileOutput a seed q g = withFinal (fileOutput a seed p f) y) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof (leafOracle a seed p)) (fileStatement a seed f) f.proof).αF =
      (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof (leafOracle a seed q)) (fileStatement a seed g) g.proof).αF := by
  have orig := (file_challenges p a seed f).1
  have alt := (file_challenges q a seed g).1
  refine orig.trans ((congrArg CheckpointFinalEntry.decode ?_).trans alt.symm)
  change alphaWords (fileOutput a seed p f) = alphaWords (fileOutput a seed q g)
  rw [retry,withFinal_alpha]

open CheckpointBlockMatch RoK.SelectedCheckpoint

theorem first_pair (p q : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (finalInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : finalInput a seed r.1 p = finalInput a seed t.1 q)
    (distinct : CheckpointFinalEntry.decode (finalWords (fileOutput a seed p r.1)) ≠
      CheckpointFinalEntry.decode (finalWords (fileOutput a seed q t.1))) :
    let l := CheckpointLeaf.read a seed (leafOracle a seed p) r
    let v := CheckpointLeaf.read a seed (leafOracle a seed q) t
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map RqC.toRq
    (Bounded a seed r.1 l ∧ Bounded a seed r.1 v ∧
      M *ᵥ w.1 = (fun i => RqC.toRq (r.1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq (r.1.fresh.1 i))) ∨
      (r.1.running ≠ t.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest t.1.running) := by
  have blocks := compatible_blocks a seed A p q r t s one two cleanP cleanQ site agree same
  have hr := CheckpointFileSchedule.accepted_index a seed r.1 ((verified_row a seed p A r).mp one).2
  have ht := CheckpointFileSchedule.accepted_index a seed t.1 ((verified_row a seed q A t).mp two).2
  exact interpolate_pair a seed p q A r t one two (matching_checkpoints a seed r.1 t.1 hr ht blocks) distinct

end ProtogaLattice.Exec.IVC.CheckpointBlockLeaf
