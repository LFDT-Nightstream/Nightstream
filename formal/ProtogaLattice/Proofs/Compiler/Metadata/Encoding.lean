import ProtogaLattice.Implementation.IVC.Compiler.Cutoff
import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Reading the metadata words from a complete CCS shape on a finite byte-stack machine
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Metadata

open Turing Protocols.IVC.BytePipeline

def cutoff : Protocols.IVC.BytePipeline.Program Bool CompilerCutoff.Label (Option UInt8) :=
  ⟨false, CompilerCutoff.machine.main, none, CompilerCutoff.machine.m⟩

def sections : Protocols.IVC.BytePipeline.Program ShapeMatrix.Stack ShapeMatrix.Label (Option UInt8) :=
  ⟨.main, .cutoff, none, ShapeMatrix.machine.m⟩

def matrix : Protocols.IVC.BytePipeline.Program MatrixReader.Stack MatrixReader.Label MatrixReader.Reg :=
  ⟨.main, .limit, RowCompare.init, MatrixReader.machine.m⟩

theorem cutoff_run : cutoff.Computes shapeBytes ShapeMatrix.cutoffTape := by
  refine ⟨Polynomial.C 2 * Polynomial.X + Polynomial.C 2, fun S => ?_⟩
  let tail := bits (ccsWords S.ccs).tail
  obtain ⟨run⟩ := CompilerCutoff.cutoff_time S.rows tail
  change Nonempty (TM2OutputsInTime cutoff.tm (MatrixReader.word S.rows ++ tail)
    (some (MatrixReader.word (CompilerCutoff.cutoff S.rows) ++ tail)) _)
  have word₁ : bits [S.rows] = MatrixReader.word S.rows := by simp [bits,MatrixReader.word,CellReader.digits]
  have word₂ : bits [CompilerCutoff.cutoff S.rows] = MatrixReader.word (CompilerCutoff.cutoff S.rows) := by
    simp [bits,MatrixReader.word,CellReader.digits]
  rw [word₁,word₂] at run
  refine ⟨{ steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := run.steps_le_m.trans ?_ }⟩
  change 2 * (CellReader.digits S.rows).length + 2 ≤
    (Polynomial.C 2 * Polynomial.X + Polynomial.C 2).eval (MatrixReader.word S.rows ++ tail).length
  simp [MatrixReader.word,Polynomial.eval_add,Polynomial.eval_mul,CellReader.digits]

theorem sections_run : sections.Computes ShapeMatrix.cutoffTape MatrixReader.matrixTape := by
  refine ⟨Polynomial.C 3 * Polynomial.X^3 + Polynomial.C 25 * Polynomial.X^2 +
    Polynomial.C 40 * Polynomial.X + Polynomial.C 20, fun S => ?_⟩
  let lo := (S.rows - 10)/4+4
  obtain ⟨run⟩ := ShapeMatrix.parse_sections lo S.ccs.terms (S.ccs.mats 0) (ShapeMatrix.tailBytes S)
  have eq : ShapeMatrix.cutoffTape S = ShapeMatrix.sectionTape lo S.ccs.terms (S.ccs.mats 0) (ShapeMatrix.tailBytes S) :=
    ShapeMatrix.sectionTape_shape S lo
  rw [eq]
  refine ⟨{ steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_ }⟩
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X,MatrixReader.matrixTape]
    using run.steps_le_m

theorem matrix_run : matrix.Computes MatrixReader.matrixTape (fun S => bits (shapeWords S)) := by
  refine ⟨Polynomial.C 5 * Polynomial.X^2 + Polynomial.C 25 * Polynomial.X + Polynomial.C 3, fun S => ?_⟩
  obtain ⟨run⟩ := MatrixReader.table_time ((S.rows - 10)/4+4) (S.ccs.mats 0)
  refine ⟨{ steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_ }⟩
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X,MatrixReader.matrixTape]
    using run.steps_le_m

def reader := thenRun (thenRun cutoff sections) matrix

theorem reader_run : reader.Computes shapeBytes (fun S => bits (shapeWords S)) :=
  ((cutoff_run.thenRun cutoff sections sections_run).thenRun _ matrix matrix_run)

/-- HyperNova Definition 12. The reader takes the complete binary encoding of any v1 CCS
shape and returns its metadata words in matrix order. -/
theorem shapeWords_polytime : polytime shapeBytes bits shapeWords := by
  obtain ⟨p, runs⟩ := reader_run
  refine ⟨{ tm := reader.tm
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := p
            outputsFun := fun S => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  let run := Classical.choice (runs S)
  refine { steps := run.steps, steps_le_m := run.steps_le_m, evals_in_steps := ?_ }
  change (flip bind reader.tm.step)^[run.steps] (some (initList reader.tm ((shapeBytes S).map id))) =
    some (haltList reader.tm ((bits (shapeWords S)).map id))
  erw [List.map_id,List.map_id]
  exact run.evals_in_steps

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Metadata
