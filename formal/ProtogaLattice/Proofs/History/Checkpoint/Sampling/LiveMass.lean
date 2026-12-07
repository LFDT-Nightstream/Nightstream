import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow

/-! # Final checkpoint selected on the actual accepted trace at deployed Poseidon2 -/

namespace ProtogaLattice.Exec.IVC.CheckpointLiveMass
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointHistoryReplay CheckpointReachedPair LaneCost
  CheckpointBlockChosen CheckpointBlockExposure CheckpointPermutation CheckpointSiteLaw CheckpointBlockVisit
  CheckpointBlockFamily CheckpointFinalBlock CheckpointPhysicalPair CheckpointFixedMass Protocols.IVC
  RoK.PermQuery RoK.SelectedCheckpoint
open OracleComp OracleSpec
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (stage : Stage setup) (f : File setup.app (List.ofFn setup.seed))
local notation "world" => CheckpointDeployedWorld.world
local notation "program" => forward (checkedProgram setup.app (List.ofFn setup.seed) (submit setup stage))
local notation "input" => finalInput setup.app (List.ofFn setup.seed) f world
local notation "original" => ((f,f.witness) : Row setup.app (List.ofFn setup.seed))
variable (pending : (StageProjection.split (stateAt setup stage world).2).2 = some f)
  (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))

include pending accepted in
theorem live :
    ∃ s, (inspect input program []).run (answer world) = .found s ∧
      RoK.Agrees world s.before ∧ input ∉ s.before.map Prod.fst ∧
      s.before.length < ((program).trace (answer world)).length ∧
      (program).run (answer world) = some original := by
  have ret := CheckpointPhysicalPacket.submitted (stateAt setup stage world) (packet setup stage) world (emits setup stage world)
  let pack := fun file : File setup.app (List.ofFn setup.seed) => (file,file.witness)
  have emitted : evalWithAnswerFn (answers world) (simulateQ (lower setup.app (List.ofFn setup.seed)) (submit setup stage)) = some original :=
    ret.trans (congrArg (Option.map pack) pending)
  obtain ⟨s,found,agree,fresh,resume,follow⟩ := accepted_site setup.app (List.ofFn setup.seed) world (submit setup stage) original emitted
    (CheckpointDeployedWorld.checked setup.app (List.ofFn setup.seed) f accepted)
  obtain ⟨same,trace⟩ := follow world agree
  refine ⟨s,found,agree,fresh,?_,(forward_run world _).trans (same.trans resume)⟩
  apply lt_of_lt_of_eq _ (congrArg List.length trace).symm
  simp only [List.length_append,List.length_map,List.length_reverse,List.length_cons]
  omega

include pending accepted in
theorem live_mass (c : Limits) (L : ℕ) (space : ((program).trace (answer world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (inspect input program []).run (answer world) = .found s ∧
      ∃ (agree : RoK.Agrees world s.before) (fresh : input ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        let read := report setup.app (List.ofFn setup.seed) input s.next s.before
        let one := proposal ⟨world,agree⟩ fresh room read c.slack
        let score := CheckpointDeployedMass.score setup stage
        let measure := fun out : Option (World × Row setup.app (List.ofFn setup.seed)) => score (out.map (fun v => recovered setup.app (List.ofFn setup.seed) world (original,v)))
        CheckpointDeployedMass.stageMass setup c stage L =
          reject one ^ c.inner * score none + contribution one measure * Retry.calls (reject one) c.inner +
            CheckpointDeployedMass.cutoffCorrection setup c stage L := by
  obtain ⟨s,site,agree,fresh,size,returned⟩ := live setup stage f pending accepted
  have room := size.trans_le space
  refine ⟨s,site,agree,fresh,room,?_⟩
  unfold CheckpointDeployedMass.stageMass value
  dsimp only
  rw [returned]
  dsimp only
  rw [site]
  dsimp only
  rw [dite_eq_left (show RoK.Agrees world s.before ∧ input ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 from ⟨agree,fresh,room⟩)]

end ProtogaLattice.Exec.IVC.CheckpointLiveMass
