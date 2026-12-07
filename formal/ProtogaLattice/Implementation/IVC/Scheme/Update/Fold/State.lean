import ProtogaLattice.Implementation.IVC.Scheme.Update.Fold.Output
import ProtogaLattice.Proofs.Cost.Update.Snapshot

/-!
# The base and resumed prover states consumed by a clear-prefix update
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldOutput

open Circuit CompilerModel Protocols.IVC

attribute [local instance] fact_nonSquare_v1

def beforeFold (u : Update) : Option u.1.lane.ProverState :=
  let X := u.1.lane
  let lay := v1LaneLayout u.1.h8 u.1.seed u.1.block u.1.spans
  match u.2.prior with
  | none => some (X.proveStep lay u.2.z0 0 (X.startState u.2.z0) u.2.advice)
  | some p => do
    let (U,_) ← laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
      ⟨X.pp,u.2.i-1,p.running,p.fresh.1,p.fresh.2⟩ (encodeStackProof p.proof)
    pure (X.resumeState lay u.2.i u.2.z0 u.2.zi p U u.2.advice)

def request (a : UpdateCount.AcceptedUpdate) (ps : a.val.1.lane.ProverState) : ProverInput :=
  ⟨UpdateInput.key a,(UpdateCountSnapshot.lane_eq a).symm ▸ ps⟩

def tagged {e : ℕ} (X : LaneIVC Params.v1Modulus 2 64 64 17 6 19 e 4 3 1) (ps : X.ProverState) : List UInt8 :=
  let out := X.fold ps
  1 :: X.clearProofBytes ⟨ps.run.acc,ps.fresh,out.1,out.2.w⟩

theorem tagged_cast {e : ℕ} (X Y : LaneIVC Params.v1Modulus 2 64 64 17 6 19 e 4 3 1) (eq : X=Y) (ps : X.ProverState) :
    tagged X ps = tagged Y (eq ▸ ps) := by cases eq; rfl

theorem request_clear (a : UpdateCount.AcceptedUpdate) (ps : a.val.1.lane.ProverState) :
    tagged a.val.1.lane ps = clear (request a ps) :=
  tagged_cast _ _ (UpdateCountSnapshot.lane_eq a).symm ps

theorem next (u : Update) :
    u.nextBytes = ((beforeFold u).map (tagged u.1.lane)).getD [0] := by
  cases hp : u.2.prior with
  | none => simp only [Update.nextBytes,LaneIVC.extendPrefix,beforeFold,hp]; rfl
  | some p =>
    simp only [Update.nextBytes,LaneIVC.extendPrefix,beforeFold,hp]
    let X := u.1.lane
    cases hv : laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
        ⟨X.pp,u.2.i-1,p.running,p.fresh.1,p.fresh.2⟩ (encodeStackProof p.proof) <;> rfl

theorem next_some (a : UpdateCount.AcceptedUpdate) (ps : a.val.1.lane.ProverState)
    (steps : beforeFold a.val = some ps) : a.val.nextBytes = clear (request a ps) := by
  rw [next,steps]
  exact request_clear a ps

end ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldOutput
