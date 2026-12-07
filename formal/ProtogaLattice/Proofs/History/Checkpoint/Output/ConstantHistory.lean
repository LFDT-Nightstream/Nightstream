import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Submission
import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow
import ProtogaLattice.Proofs.History.Recovery.Base.Driver

/-! # The deployed replay loss for a constant clear claim at a fixed setup -/

namespace ProtogaLattice.Exec.IVC.CheckpointConstantHistory
open AdaptiveFoldGame CheckpointReachedPair CheckpointHistoryReplay HistoryAdaptiveFork.ChosenFile
  InitialHistoryRecord LaneCost Protocols.IVC
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

theorem first_miss (setup : KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (claim : Claim setup.lane.types setup.lane.types.RunningWitness) (d : ℕ)
    (f : File setup.app (List.ofFn setup.seed))
    (pending : (StageProjection.split (InitialHistoryRecord.record ⟨setup,claim⟩).2).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))
    (nonzero : f.fresh.1 ≠ 0) :
    CheckpointDeployedMass.mass setup schedule cap (d+1) (CheckpointClearHistory.start setup (pure claim)) = 1 := by
  rw [← CheckpointDeployedMass.reached_exact]
  have same : CheckpointClearHistory.start setup (pure claim) = pure (InitialHistoryRecord.record ⟨setup,claim⟩).2 := by
    unfold CheckpointClearHistory.start
    rfl
  rw [same]
  have hit (t : Tapes schedule (d+1)) : CheckpointCappedHistory.occurs setup schedule cap
      (CheckpointCappedHistory.missed setup) (d+1) (pure (InitialHistoryRecord.record ⟨setup,claim⟩).2)
      t CheckpointDeployedWorld.world := Or.inl
        (CheckpointFixedRow.deployed_missed setup (schedule d) (cap d) _ f pending accepted nonzero t.1)
  apply Eq.trans _ (Fintype.expect_const (ι := Tapes schedule (d+1)) (1:ℝ))
  exact Finset.expect_congr rfl (fun t _ => ite_eq_left (hit t))

theorem accepted_file (setup : KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (claim : Claim setup.lane.types setup.lane.types.RunningWitness)
    (p : FinalProof setup.lane.types setup.lane.types.RunningWitness)
    (proof : claim.proof = some p) (multi : 2 ≤ claim.steps)
    (ok : clearAccepts setup.app (List.ofFn setup.seed) claim) (nonzero : p.fresh.1 ≠ 0) :
    CheckpointDeployedMass.mass setup schedule cap (CheckpointBaseDriver.depth claim.steps)
      (CheckpointClearHistory.start setup (pure claim)) = 1 := by
  have accepted := (setup.lane.verifyAccepts claim.steps claim.z0 claim.zn claim.proof).mp ok
  simp only [Scheme.Accepts,proof] at accepted
  obtain ⟨_,_,U,verified,dec⟩ := accepted
  let f : FoldClaim setup.lane.types := ⟨claim.steps-1,p.running,p.fresh,p.proof,U,p.decider⟩
  have pending : Pending.start setup.lane.scheme (fun _ _ w => w) claim =
      .fold claim.steps claim.z0 claim.zn [] f := by
    simp only [Pending.start,proof,verified]
    rfl
  have row : (StageProjection.split (InitialHistoryRecord.record ⟨setup,claim⟩).2).2 = some f := by
    change (StageProjection.split (claim,Pending.start setup.lane.scheme (fun _ _ w => w) claim)).2 = some f
    rw [pending]
    rfl
  have positive : 0 < (CheckpointBaseDriver.depth claim.steps).val := by
    simp only [CheckpointBaseDriver.depth]; omega
  obtain ⟨d,depth⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt positive)
  rw [depth]
  have count : f.folds + 1 = claim.steps := by change claim.steps-1+1 = _; omega
  exact first_miss setup schedule cap claim d f row
    ⟨verified,setup.lane.finalCheck_relaxes v1LaneGamma
      (v1LaneGamma_ge setup.app.room (List.ofFn setup.seed) setup.app.block setup.app.spans) (count.symm ▸ dec)⟩ nonzero

theorem submitted (s : Kind14History.Submission) (z : Kind14History.Seed) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (multi : 2 ≤ s.steps.toNat)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    ∃ claim p, s.read z = some claim ∧ claim.proof = some p ∧
      (p.fresh.1 ≠ 0 → CheckpointDeployedMass.mass (s.key z) schedule cap (CheckpointBaseDriver.depth claim.steps)
        (CheckpointClearHistory.start (s.key z) (pure claim)) = 1) := by
  obtain ⟨z0,zn,fp,h0,hn,wire,valid⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  let claim : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness := ⟨s.steps.toNat,z0,zn,fp⟩
  have read := (Kind14History.read_iff s z claim).2 ⟨rfl,h0,hn,wire⟩
  have accept : clearAccepts s.app (List.ofFn z) claim := ((s.key z).lane.verifyAccepts ..).mpr valid
  cases hp : fp with
  | none =>
    change (s.key z).lane.scheme.Accepts (s.key z).lane.finalCheck ⟨s.steps.toNat,z0,zn,fp⟩ at valid
    simp only [Scheme.Accepts,hp] at valid
    omega
  | some p =>
    exact ⟨claim,p,read,hp,accepted_file (s.key z) schedule cap claim p hp multi accept⟩

end ProtogaLattice.Exec.IVC.CheckpointConstantHistory
