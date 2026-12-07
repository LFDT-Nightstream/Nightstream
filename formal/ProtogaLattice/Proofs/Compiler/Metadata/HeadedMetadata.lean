import ProtogaLattice.Proofs.Compiler.Metadata.Encoding
import ProtogaLattice.Implementation.Machines.Bytecode.KeepHeader

/-!
# Returning the declared dimensions with the source words of a CCS shape
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.HeadedMetadata

open Turing Protocols.IVC

def tape (S : Shape) := bits (S.rows :: S.cols :: shapeWords S)

def reader := KeepHeader.program Metadata.reader

theorem dimensions (S : Shape) :
    shapeBytes S = KeepHeader.header (CellReader.digits S.rows) (CellReader.digits S.cols) ++
      bits (ccsWords S.ccs).tail.tail := by
  change MatrixReader.word S.rows ++ (MatrixReader.word S.cols ++ bits (ccsWords S.ccs).tail.tail) = _
  simp [KeepHeader.header,MatrixReader.word,List.append_assoc]

theorem reader_run : reader.Computes shapeBytes tape := by
  obtain ⟨t,h⟩ := Metadata.reader_run
  refine ⟨t + Polynomial.C 3 * Polynomial.X + Polynomial.C 2, fun S => ?_⟩
  have run := h S
  obtain ⟨base⟩ := KeepHeader.keep_time Metadata.reader (CellReader.digits S.rows) (CellReader.digits S.cols)
    (bits (ccsWords S.ccs).tail.tail) (bits (shapeWords S)) (CellReader.comma_not_mem _) (CellReader.comma_not_mem _) _
    (by rw [← dimensions]; exact run)
  rw [← dimensions] at base
  have output : tape S = KeepHeader.header (CellReader.digits S.rows) (CellReader.digits S.cols) ++ bits (shapeWords S) := by
    simp [tape,ShapeMatrix.bits_cons,KeepHeader.header,MatrixReader.word,List.append_assoc]
  rw [output]
  refine ⟨{ steps := base.steps, evals_in_steps := base.evals_in_steps, steps_le_m := base.steps_le_m.trans ?_ }⟩
  have size := congrArg List.length (dimensions S)
  simp only [List.length_append] at size
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X]
  omega

theorem polytime_of_run {α β K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : BytePipeline.Program K L V) (input : α → List UInt8) (output : β → List UInt8) (f : α → β)
    (computed : p.Computes input (fun x => output (f x))) : polytime input output f := by
  obtain ⟨q,h⟩ := computed
  refine ⟨{ tm := p.tm
            time := q
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            outputsFun := fun x => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  let run := Classical.choice (h x)
  refine { steps := run.steps, steps_le_m := run.steps_le_m, evals_in_steps := ?_ }
  change (flip bind p.tm.step)^[run.steps] (some (initList p.tm ((input x).map id))) =
    some (haltList p.tm ((output (f x)).map id))
  erw [List.map_id,List.map_id]
  exact run.evals_in_steps

/-- HyperNova Definition 12. A single finite machine returns both declared dimensions,
followed by every recovered metadata word, on the complete binary encoding of any v1 shape. -/
theorem headed_words_polytime : polytime shapeBytes bits (fun S => S.rows :: S.cols :: shapeWords S) :=
  polytime_of_run reader _ _ _ reader_run

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.HeadedMetadata
