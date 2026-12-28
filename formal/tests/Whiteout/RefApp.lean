import tests.Whiteout.RefPad
import tests.Whiteout.Prover

/-! # The registered create prover issues an aligned and satisfied application -/

namespace Whiteout.RefApp
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Exec.IVC.DirectFresh

private def appMask (m : Message) : Slots E := fun i => slots m ⟨i.val,by omega⟩

private structure Call where
  draws : ℕ
  reg : Joint.Registered draws
  shape : CreateProfile reg.batches reg.profile.wVars
  lanes : PrivateLanes reg
  W : ℕ → ZMod Q
  valid : Cleared reg.batches reg.weights (RegisteredLanes.embedTable W) reg.profile.wVars
  commitment : ByteArray
  padCommitment : ByteArray

private def issue (c : Call) (m : Message) :=
  Execution.prove c.reg c.shape c.commitment c.padCommitment c.W (appMask m)

private def instanceFor (c : Call) (wire : Slots E) (t : Trace) : Adapter.Instance :=
  let reg := Execution.registration c.reg c.shape
  ⟨reg,Execution.coefficients c.reg c.shape reg t,c.commitment,c.padCommitment,wire⟩

private def relation (c : Call) (wire : Slots E) (t : Trace) :=
  (instanceFor c wire t).rows t

private theorem layout (c : Call) (wire : Slots E) (t : Trace) :
    Aligned (relation c wire t) := (Residual.build_layout ..).2

private theorem satisfied (c : Call) (wire : Slots E) (t : Trace) (m : Message)
    (sent : issue c m = some (wire,t)) :
    Satisfied (registeredInputs c.reg c.shape (Execution.draws t))
      (RegisteredLanes.embedTable c.W) (appMask m) wire :=
  (Execution.issue_correct c.shape c.reg.split.group c.reg.weights (publicTable c.reg)
    (Execution.session c.reg c.shape c.commitment c.padCommitment) _ (appMask m) wire t
    c.lanes.data c.reg.batchDegree c.valid sent).2

private theorem checked (p : Inputs E) (wire z : Slots E) (t : Trace) (W : ℕ → E)
    (h : (Execution.coefficientsOf p).inputs t p.weights = p)
    (sat : Satisfied p W z wire) (x : Adapter.Instance)
    (hc : x.coefficients = Execution.coefficientsOf p) (hw : x.wire = wire) :
    (x.rows t).check z = true ∧ wire 358 - z 358 = mle (List.ofFn t.rho) W := by
  rw [Adapter.rows_eq x t p.weights,hc,hw,h]
  have rho : t.rho = p.rho := congrArg Inputs.rho h
  rw [rho]
  exact (Residual.checked_iff p _ _ W z wire rfl rfl rfl).mpr sat

private theorem rows (c : Call) (wire : Slots E) (t : Trace) (m : Message) (a : Head)
    (sent : issue c m = some (wire,t)) :
    (relation c wire t).check (pads appPads (nativeVec a m middle)) = true ∧
    wire 358 - slots m 358 = mle (List.ofFn t.rho) (RegisteredLanes.embedTable c.W) := by
  rw [app]
  exact checked _ wire (appMask m) t _ (Execution.inputs_eq c.reg c.shape t)
    (satisfied c wire t m sent) (instanceFor c wire t) rfl rfl

end
end Whiteout.RefApp
