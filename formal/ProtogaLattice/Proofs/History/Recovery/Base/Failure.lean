import ProtogaLattice.Proofs.History.Recovery.Base.Residual

/-! # Verifier conditions on a missed one-step clear history -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseFailure
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointHistoryReplay
  CheckpointReachedPair InitialHistoryRecord AdaptiveChildStage LaneCost
attribute [local instance] Circuit.fact_nonSquare_v1

theorem start_file {T : Types} {P : Type} (S : Scheme T) (R : Relations T) (claim : Claim T P)
    (dec : ℕ → T.Running → P → Prop) (ext : ℕ → T.Running → P → T.RunningWitness)
    (sound : ∀ n U p, dec n U p → R.running n U (ext n U p))
    (one : claim.steps = 1) (ok : S.Accepts dec claim) :
    ∃ f, Pending.start S ext claim = .fold 1 claim.z0 claim.zn [] f ∧ f.folds = 0 ∧ f.Accepted S R := by
  cases h : claim.proof with
  | none =>
    simp [Scheme.Accepts,h,one] at ok
  | some p =>
    simp only [Scheme.Accepts,h,one] at ok
    obtain ⟨_,_,U,v,run⟩ := ok
    change S.verify S.key 0 p.running p.fresh p.proof = some U at v
    refine ⟨⟨0,p.running,p.fresh,p.proof,U,ext 1 U p.decider⟩,?_,rfl,v,sound 1 U _ run⟩
    simp [Pending.start,h,one,v]

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
local notation "pinned" => CheckpointDeployedWorld.world

def Residual (f : File setup.app seed) : Prop :=
  let w := CheckpointBaseOpening.recover setup.app seed f
  RqC.toRq (setup.lane.foldChallenge f) = 0 ∨
    ¬ (setup.app.relation seed).running f.folds f.running 0 ∨
    (∃ j, 1 < RqC.infNorm (w j)) ∨
    setup.lane.dk.cs.satC (pubZC setup.lane.lay setup.lane.dk.cs f.fresh.2 w) = false

theorem failure (A : CheckpointClearHistory.Producer setup) (c : Limits) (L : ℕ) (bits : c.Tape) :
    let claim := CheckpointClearHistory.original setup A pinned
    let first := CheckpointClearHistory.start setup A
    let record := stateAt setup first pinned
    let final := stateAt setup (CheckpointBaseReader.advance setup c first L bits) pinned
    claim.steps = 1 → clearAccepts setup.app seed claim →
    (¬ ∃ e, final.2.2 = .done e ∧ e.Valid setup.lane.scheme (setup.app.relation seed) claim) →
    ∃ f, (StageProjection.split record.2).2 = some f ∧ f.folds = 0 ∧
      f.Accepted setup.lane.scheme (setup.app.relation seed) ∧ Residual setup f := by
  intro claim first record final one ok failed
  have verified := (setup.lane.verifyAccepts claim.steps claim.z0 claim.zn claim.proof).mp ok
  obtain ⟨f,pending,base,accept⟩ := start_file setup.lane.scheme (setup.app.relation seed) claim
    setup.lane.finalCheck (fun _ _ w => w) (fun _ _ _ h =>
      setup.lane.finalCheck_relaxes v1LaneGamma
        (v1LaneGamma_ge setup.app.room seed setup.app.block setup.app.spans) h) one verified
  have state := eq_of_heq (Sigma.mk.inj (CheckpointClearHistory.start_value setup A pinned)).2
  change record.2 = (claim, Pending.start setup.lane.scheme (fun _ _ w => w) claim) at state
  have row : (StageProjection.split record.2).2 = some f := by rw [state,pending]; rfl
  refine ⟨f,row,base,accept,?_⟩
  by_contra good
  simp only [Residual,not_or,not_not,not_exists,Nat.not_lt,Bool.not_eq_false] at good
  have hit := (CheckpointBaseResidual.file_iff setup.app seed f accept good.1).2 good.2
  exact failed (CheckpointBaseReader.accepted setup c A L bits f _ one.le ok row base hit)

theorem zero_folded_commitment (setup : KeyInput) (c : Limits)
    (A : CheckpointClearHistory.Producer setup) (L : ℕ) (bits : c.Tape)
    (f : File setup.app (List.ofFn setup.seed))
    (zero : f.folded.cm = 0) (nonzero : f.witness ≠ 0) :
    let original := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let first := CheckpointClearHistory.start setup A
    let record := stateAt setup first CheckpointDeployedWorld.world
    original.steps = 1 → clearAccepts setup.app (List.ofFn setup.seed) original →
    (StageProjection.split record.2).2 = some f →
    ∃ result, (stateAt setup (CheckpointBaseReader.advance setup c first L bits) CheckpointDeployedWorld.world).2.2 = .done result ∧
      result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) original := by
  intro original first record steps ok row
  have accepts := (setup.lane.verifyAccepts original.steps original.z0 original.zn original.proof).mp ok
  obtain ⟨file,pending,base,verified⟩ := start_file setup.lane.scheme
    (setup.app.relation (List.ofFn setup.seed)) original setup.lane.finalCheck (fun _ _ w => w)
    (fun _ _ _ h => setup.lane.finalCheck_relaxes v1LaneGamma
      (v1LaneGamma_ge setup.app.room _ setup.app.block setup.app.spans) h) steps accepts
  have state := eq_of_heq (Sigma.mk.inj (CheckpointClearHistory.start_value setup A CheckpointDeployedWorld.world)).2
  change record.2 = (original, Pending.start setup.lane.scheme (fun _ _ w => w) original) at state
  rw [state,pending] at row
  obtain rfl := Option.some.inj row
  obtain ⟨o,hit,_⟩ := CheckpointBaseReader.zero_commitment_hit setup.app (List.ofFn setup.seed)
    file (setup.lane.foldChallenge file) verified zero nonzero
  exact CheckpointBaseReader.accepted setup c A L bits file o steps.le ok (by rw [state,pending]; rfl) base hit

end ProtogaLattice.Exec.IVC.CheckpointBaseFailure
