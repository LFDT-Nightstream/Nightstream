import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Fresh.State
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fold.State

/-!
# Agreement of clear fold outputs after transporting prover states
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldAgreement

open Circuit CompilerModel UpdateCount UpdateFoldOutput
open UpdateInput.Fresh (StateData stateData)

attribute [local instance] fact_nonSquare_v1

private def readState {e : ℕ} (X : LaneIVC Params.v1Modulus 2 64 64 17 6 19 e 4 3 1)
    (width : X.zw = 4) (words : X.dk.cs.w + X.dk.cs.w = 8) (ps : X.ProverState) : StateData :=
  ⟨fun i => ps.zi (i.cast width.symm), ps.run.index, ps.run.acc, ps.run.w, ps.fresh.1,
   fun i => ps.fresh.2 (i.cast words.symm), ps.w⟩

theorem readState_cast {e : ℕ} (X Y : LaneIVC Params.v1Modulus 2 64 64 17 6 19 e 4 3 1)
    (same : X = Y) (width : X.zw = 4) (words : X.dk.cs.w + X.dk.cs.w = 8)
    (width' : Y.zw = 4) (words' : Y.dk.cs.w + Y.dk.cs.w = 8) (ps : X.ProverState) :
    readState Y width' words' (same ▸ ps) = readState X width words ps := by cases same; rfl

private def data (p : ProverInput) := readState p.setup.lane rfl rfl p.state

theorem request_data (a : AcceptedUpdate) (ps : a.val.1.lane.ProverState) :
    data (request a ps) = stateData a.val.1 ps :=
  readState_cast _ _ (UpdateCountSnapshot.lane_eq a).symm rfl rfl rfl rfl ps

theorem clear_eq (a b : AcceptedUpdate) (pa : a.val.1.lane.ProverState) (pb : b.val.1.lane.ProverState)
    (agree : UpdateCountSnapshot.Agrees a b) (states : stateData a.val.1 pa = stateData b.val.1 pb) :
    clear (request a pa) = clear (request b pb) := by
  have same := (request_data a pa).trans (states.trans (request_data b pb).symm)
  apply UpdateFoldOutput.clear_eq
  · refine ⟨List.ofFn_injective ((UpdateInput.key_seed a).trans (agree.seed.trans (UpdateInput.key_seed b).symm)),
      ?_,congrArg (fun d => wordBytes 8 d.index) same,congrArg StateData.acc same,
      congrArg StateData.runningOpening same,congrArg StateData.publicWords same,congrArg StateData.freshOpening same,
      agree.circuit,agree.layout⟩
    change (UpdateInput.key a).lane.pp = (UpdateInput.key b).lane.pp
    rw [UpdateCountSnapshot.lane_eq a,UpdateCountSnapshot.lane_eq b]
    exact agree.digest
  · exact congrArg StateData.cm same

end ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldAgreement
