import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.RowMachine

/-! # Serializing all four forms at the current matrix row -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterFourForms
open AdaptiveFoldGame PhysicalBitProgram Protocols.IVC CheckpointParameterRows CheckpointParameterRowScan
open FoldProjectionMachine (frame)
local notation "SparseCell" => CheckpointParameterCell.Cell

abbrev Input := ℕ × (Fin 4 → List SparseCell)
def pack (f : Fin 4 → List Bool) := frame (frame (f 0) (f 1)) (frame (f 2) (f 3))
def source (p : Input) := frame (CanonicalStageWire.nat.encode p.1) (pack fun i => body (p.2 i))
def fields (e : Expr) : Fin 4 → Expr := ![e.fst.fst,e.fst.snd,e.snd.fst,e.snd.snd]
def bundle (f : Fin 4 → Expr) := Expr.frame (.frame (f 0) (f 1)) (.frame (f 2) (f 3))
def parts (p : Input) (i : Fin 4) := takeRow p.1 (p.2 i)
def bytes (p : Input) := seedBits (CompilerModel.bits
  (words (parts p 0).1 ++ words (parts p 1).1 ++ words (parts p 2).1 ++ words (parts p 3).1))
def output (p : Input) := frame (bytes p) (pack fun i => body (parts p i).2)

theorem field_eval (e : Expr) (bs : List Bool) (f : Fin 4 → List Bool) (eqn : e.eval bs = pack f) (i : Fin 4) :
    (fields e i).eval bs = f i := by
  fin_cases i <;> simp [fields,Expr.eval,eqn,pack,Split.fst_frame,Split.snd_frame]

attribute [local irreducible] PhysicalPolynomial.Computes seedBits CheckpointParameterRowMachine.output in
theorem read (i : Fin 4) :
    PhysicalPolynomial.Computes source (fun p => CheckpointParameterRowMachine.output (p.1,p.2 i)) := by
  let get := Expr.frame Expr.input.fst (fields Expr.input.snd i)
  have correct (p : Input) : get.eval (source p) = CheckpointParameterRowMachine.source (p.1,p.2 i) := by
    have picked := field_eval Expr.input.snd (source p) (fun i => body (p.2 i)) (Split.snd_frame ..) i
    rw [show get = Expr.frame .. from rfl,Expr.eval.eq_4,picked]
    exact congrArg (fun r => frame r _) (Split.fst_frame ..)
  have prepare : PhysicalPolynomial.Computes source (fun p : Input => CheckpointParameterRowMachine.source (p.1,p.2 i)) :=
    (funext correct) ▸ PhysicalPolynomial.affine get.compileAtCost source
  exact prepare.follow (CheckpointParameterRowMachine.computes.on (fun p : Input => (p.1,p.2 i)))

noncomputable def assemble :=
  let fs := fields .input
  let append := PhysicalOpeningParts.append
  Expr.frame (append (append (append (fs 0).fst (fs 1).fst) (fs 2).fst) (fs 3).fst)
    (bundle fun i => (fs i).snd)

attribute [local irreducible] PhysicalPolynomial.Computes seedBits in
theorem computes : PhysicalPolynomial.Computes source output := by
  let values (p : Input) (i : Fin 4) := CheckpointParameterRowMachine.output (p.1,p.2 i)
  have prepared : PhysicalPolynomial.Computes source (fun p => pack (values p)) :=
    ((read 0).frame (read 1)).frame ((read 2).frame (read 3))
  apply prepared.follow
  have correct (p : Input) : assemble.eval (pack (values p)) = output p := by
    have field (i : Fin 4) := field_eval Expr.input (pack (values p)) (values p) rfl i
    simp only [assemble,Expr.eval.eq_4,bundle,PhysicalOpeningParts.append_eval,Expr.eval.eq_2,Expr.eval.eq_3,field]
    simp only [values,CheckpointParameterRowMachine.output,Split.snd_frame,Split.fst_frame,output,pack,bytes,parts,
      CompilerModel.bits,seedBits,List.flatMap_append]
  exact (funext correct) ▸ PhysicalPolynomial.affine assemble.compileAtCost (fun p => pack (values p))
end ProtogaLattice.Exec.IVC.CheckpointParameterFourForms
