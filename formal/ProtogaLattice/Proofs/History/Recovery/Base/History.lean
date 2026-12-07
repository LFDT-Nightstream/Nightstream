import ProtogaLattice.Proofs.History.Recovery.Base.Reader

/-! # Returning the original one-step application witness from its honest clear proof -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseHistory
open Math Protocols Protocols.IVC AdaptiveFoldGame CheckpointReachedPair CheckpointBaseOpening
  CheckpointHistoryReplay InitialHistoryRecord AdaptiveChildStage LaneCost OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1

section
variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

theorem read_honest (lay : X.Layout) (complete : X.FPrimeComplete lay)
    (inp : Input X.types) (out : Output X.types) (transition : X.scheme.Transition inp out)
    (bounded : inp.iteration+1 < q) :
    lay.read (X.lay.decodeLaneC (X.lay.encodeLaneC (lay.write inp out))) = (inp,out) := by
  obtain ⟨h0,_,read,_,_,enc⟩ := complete inp out transition bounded
  let z := lay.write inp out
  let w := X.lay.encodeLaneC z
  have privateCols : lay.read (pubZC X.lay X.dk.cs (X.dk.cs.pubOf z) w) = lay.read (X.lay.decodeLaneC w) :=
    lay.read_priv _ _ fun j hj => by simp only [pubZC,hj,Bool.false_eq_true,ite_false]
  exact privateCols.symm.trans ((congrArg lay.read (X.pubZC_encodeLaneC z h0 enc)).trans read)

theorem done (lay : X.Layout) (complete : X.FPrimeComplete lay) (z0 : Fin X.zw → Fin q)
    (ω : Fin X.ww → Fin q) (valid : X.valid z0 ω) (γ : ℕ → ℕ) (βf β : ℕ) :
    let ps := X.proveStep lay z0 0 (X.startState z0) ω
    let f := CheckpointBaseOpening.claim X ps
    (Pending.fold 1 z0 (X.F z0 ω) [] f).advance X.scheme (X.relations γ βf β lay) (.inl (0,ps.w)) =
      .done (.history [ω]) := by
  intro ps f
  let inp : Input X.types := ⟨X.ppElems,0,z0,z0,laneInitAcc,(0,0),ω,X.zeroProof⟩
  let out : Output X.types := ⟨X.F z0 ω,laneInitAcc,X.stateHash ⟨X.ppElems,1,z0,X.F z0 ω,laneInitAcc⟩⟩
  have tr : X.scheme.Transition inp out := ⟨valid,rfl,rfl,Or.inl ⟨rfl,rfl,rfl⟩⟩
  have hread : (X.relations γ βf β lay).read ps.w = (inp,out) :=
    read_honest X lay complete inp out tr (Fact.out : q.Prime).one_lt
  unfold Pending.advance
  simp only [hread]
  have same : inp.next out = ⟨X.scheme.key,1,z0,X.F z0 ω,f.running⟩ := rfl
  have matchRead : ((X.relations γ βf β lay).read ps.w).1.next ((X.relations γ βf β lay).read ps.w).2 = ⟨X.scheme.key,1,z0,X.F z0 ω,f.running⟩ := by rw [hread]; exact same
  rw [ite_eq_left matchRead]
  rfl
end

variable (setup : KeyInput) (c : Limits)
local notation "seed" => List.ofFn setup.seed
set_option maxRecDepth 5000
local notation "lay" => v1LaneLayout setup.app.room seed setup.app.block setup.app.spans
local notation "pinned" => CheckpointDeployedWorld.world

theorem singleton (spans : setup.app.block.FitsSpans setup.app.spans)
    (z0 : Fin setup.lane.zw → Fin Params.v1Modulus) (ω : Fin setup.lane.ww → Fin Params.v1Modulus)
    (valid : setup.lane.valid z0 ω) (L : ℕ) (bits : c.Tape) :
    let ps := setup.lane.proveStep lay z0 0 (setup.lane.startState z0) ω
    let file := CheckpointBaseOpening.claim setup.lane ps
    let original : Claim setup.lane.types setup.lane.types.RunningWitness := ⟨1,z0,setup.lane.F z0 ω,setup.lane.prove lay z0 [ω]⟩
    let stage := CheckpointClearHistory.start setup (pure original)
    RqC.toRq (setup.lane.foldChallenge file) ≠ 0 →
      (stateAt setup (CheckpointBaseReader.advance setup c stage L bits) pinned).2.2 = .done (.history [ω]) := by
  intro ps file original stage nz
  let rec₀ := InitialHistoryRecord.record ⟨setup,original⟩
  have start : stateAt setup stage pinned = rec₀ := by
    exact CheckpointClearHistory.start_value setup (pure original) pinned
  have startState := eq_of_heq (Sigma.mk.inj start).2
  change (stateAt setup stage pinned).2 = (original,Pending.start setup.lane.scheme (fun _ _ w => w) original) at startState
  have pending := singleton_pending setup.app seed spans z0 ω valid
  have record : Pending.start setup.lane.scheme (fun _ _ w => w) original = Pending.fold (T := setup.lane.types) 1 z0 (setup.lane.F z0 ω) [] file := by
    dsimp only at pending
    exact pending
  have row : (StageProjection.split (stateAt setup stage pinned).2).2 = some file := by
    rw [startState]
    change (StageProjection.split (original,Pending.start setup.lane.scheme (fun _ _ w => w) original)).2 = some file
    rw [record]; rfl
  obtain ⟨eqn,opened⟩ := (CheckpointBaseOpening.singleton setup.app seed spans z0 ω valid).2 nz
  have hit := CheckpointBaseReader.deployed_hit setup.app seed file (by rfl) opened
  have step := CheckpointBaseReader.advances_directly setup c stage L bits file _ row hit
  have stepState := eq_of_heq (Sigma.mk.inj step).2
  have ended := congrArg (fun s : State setup => s.2) stepState
  apply ended.trans
  dsimp only [PhysicalPendingUpdate.recordUpdate,Prod.fst,Prod.snd]
  change Pending.advance (setup.app.scheme seed) (setup.app.relation seed) ((stateAt setup stage pinned).2.2) _ = _
  have mid := congrArg (fun s : State setup => s.2) startState
  dsimp only [Prod.snd] at mid
  have atFile := Eq.trans mid record
  rw [atFile,eqn]
  exact done setup.lane lay (Circuit.laneFprime_v1_encodes setup.app.room seed setup.app.block setup.app.spans setup.app.fits spans).2.2
    z0 ω valid v1LaneGamma 1 Params.v1.chainMSIS

end ProtogaLattice.Exec.IVC.CheckpointBaseHistory
