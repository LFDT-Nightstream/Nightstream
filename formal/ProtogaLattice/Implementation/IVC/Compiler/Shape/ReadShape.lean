import ProtogaLattice.Proofs.Compiler.Metadata.HeadedMetadata
import ProtogaLattice.Proofs.Compiler.Validation
import ProtogaLattice.Implementation.Machines.Bytecode.ValidatePayload

/-!
# Applying source validation to CCS metadata and returning the decoded source
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.StructureReader

open Turing Protocols.IVC

def accepted (S : Shape) := Validation.check S.rows S.cols (shapeWords S)

def validByte (S : Shape) : List UInt8 := [if accepted S then 1 else 0]

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]

theorem recover (p : BytePipeline.Program K L V) (tested : p.Computes HeadedMetadata.tape validByte) :
    (ValidatePayload.program p).Computes HeadedMetadata.tape
      (fun S => optionalBytes (fun src : Source => bits src.val.words) (readShape S)) := by
  obtain ⟨q,h⟩ := tested
  refine ⟨q + Polynomial.C 3 * Polynomial.X + Polynomial.C 4, fun S => ?_⟩
  have input : HeadedMetadata.tape S = KeepHeader.header (CellReader.digits S.rows) (CellReader.digits S.cols)
      ++ bits (shapeWords S) := by
    simp [HeadedMetadata.tape,ShapeMatrix.bits_cons,KeepHeader.header,MatrixReader.word,List.append_assoc]
  obtain ⟨run⟩ := ValidatePayload.validate_time p (CellReader.digits S.rows) (CellReader.digits S.cols)
    (bits (shapeWords S)) (CellReader.comma_not_mem _) (CellReader.comma_not_mem _) (accepted S) _
    (by rw [← input]; exact h S)
  rw [← input] at run
  dsimp only
  rw [← Validation.check_readShape S]
  refine ⟨{ steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_ }⟩
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X] using run.steps_le_m

def reader (p : BytePipeline.Program K L V) := BytePipeline.thenRun HeadedMetadata.reader (ValidatePayload.program p)

theorem readShape_run (p : BytePipeline.Program K L V) (tested : p.Computes HeadedMetadata.tape validByte) :
    (reader p).Computes shapeBytes (fun S => optionalBytes (fun src : Source => bits src.val.words) (readShape S)) :=
  HeadedMetadata.reader_run.thenRun _ _ (recover p tested)

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.StructureReader
