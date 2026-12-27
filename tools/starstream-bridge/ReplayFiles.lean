import scripts.Create.RegisteredReplay

open CreateHistory CreateHistory.JointCircuit
open private CreateHistory.RegisteredReplay.check from scripts.Create.RegisteredReplay
open private accept from scripts.Create.JointCells
open private Folded.verifyRegistered Folded.historyStatements from scripts.Create.FoldedRegistration

private def empty : Registration := ⟨#[#[],#[],#[],#[]],#[],#[],0⟩
private def testRow (a : Array Cell) : Registration := ⟨#[a,#[],#[],#[]],#[],#[none],0⟩

example : accept empty = true := by decide +kernel
example : accept (testRow #[⟨0,0,1⟩,⟨0,1,1⟩]) = true := by decide +kernel
example : accept (testRow #[⟨0,1,1⟩,⟨0,0,1⟩]) = false := by decide +kernel
example : accept (testRow #[⟨0,0,ProtogaLattice.Params.v1Modulus + 1⟩]) = false := by decide +kernel
example : accept {empty with spans := #[1]} = false := by decide +kernel
example : accept {empty with spans := #[2]} = false := by decide +kernel

private def historyControls : IO Unit := do
  let first := fun _ _ : Fin 3 => (0 : ProtogaLattice.Exec.IVC.Lane.CompressedPrefix.State)
  let ends := fun i _ : Fin 3 => fun _ : Fin 4 => ProtogaLattice.Exec.Memory.natWord i.val
  let ordered := Folded.historyStatements first ends
  let reversed := Folded.historyStatements first (fun i => ends (2-i))
  if List.ofFn (ordered 0).zn == List.ofFn (reversed 0).zn then
    throw (IO.userError "history ignored execution order")
  let invalid := {empty with spans := #[1]}
  let .error "invalid folded lane registration" := Folded.verifyRegistered ![empty,empty,invalid] ordered []
    | throw (IO.userError "accepted an unconstrained bit")

def main (args : List String) : IO Unit := do
  let [dir,kind,file] := args | throw (IO.userError "expected capture, mode and proof file")
  let history ← match kind with
    | "direct" => pure false
    | "history" => pure true
    | _ => throw (IO.userError "unknown proof mode")
  if history then historyControls
  CreateHistory.RegisteredReplay.check history dir file
  IO.println s!"Accepted {kind} proof using reconstructed lanes"
