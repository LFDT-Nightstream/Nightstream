import ProtogaLattice.Proofs.Compiler.Dimensions.Writer
import ProtogaLattice.Implementation.IVC.Compiler.Writers.FactorWriter
import ProtogaLattice.Proofs.Compiler.Framing.MatrixFrame

/-!
# Serializing the v1 compiler's four sparse matrices and shape header
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ShapeWriter

open Protocols.IVC BytePipeline
open MatrixReader (word cellBytes)

def source (p : Source) := bits p.val.words
def headBytes (p : Source) := bits (rows p.val :: columns p.val :: DimensionWriter.terms)
def cells (i : Fin 4) (p : Source) := (system p.val).mats i
def payload (i : Fin 4) (p : Source) := (cells i p).flatMap cellBytes
def framed (i : Fin 4) (p : Source) := word (cells i p).length ++ payload i p

theorem serialized (p : Source) : shapeBytes (shape p) =
    headBytes p ++ (framed 0 p ++ (framed 1 p ++ (framed 2 p ++ bits [0,4]))) := by
  let mats (i : Fin 4) := (cells i p).length :: (cells i p).flatMap fun c => [c.row.val,c.col.val,c.val.val]
  have raw : shapeBytes (shape p) = bits ((rows p.val :: columns p.val :: DimensionWriter.terms) ++
      ([0,1,2,3] : List (Fin 4)).flatMap mats ++ [4]) := rfl
  have frame (i : Fin 4) : bits (mats i) = framed i p := by
    dsimp only [mats]
    rw [ShapeMatrix.bits_cons,ShapeMatrix.cell_bytes]; rfl
  have empty : cells 3 p = [] := ArithmeticRows.system_s p.val
  rw [raw]
  simp only [ShapeMatrix.bits_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,frame,
    headBytes, List.append_assoc]
  rw [show framed 3 p = word 0 by simp [framed,payload,empty]]
  rfl

abbrev Computes {α : Type} (r : Routine) (i o : α → List UInt8) :=
  @BytePipeline.Program.Computes _ _ _ r.kDec r.kFin r.lFin r.vFin _ r.program i o

def join (a b : Routine) : Routine :=
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let := b.kDec
  let := b.kFin
  let := b.lFin
  let := b.vFin
  ⟨ByteAppend.program a.program b.program⟩

theorem join_run {α : Type} (a b : Routine) {input left right : α → List UInt8}
    (first : Computes a input left) (second : Computes b input right) :
    Computes (join a b) input (fun x => left x ++ right x) := by
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let := b.kDec
  let := b.kFin
  let := b.lFin
  let := b.vFin
  exact ByteAppend.computes a.program b.program first second

def matrix (p : Routine) : Routine :=
  let := p.kDec
  let := p.kFin
  let := p.lFin
  let := p.vFin
  ⟨thenRun p.program MatrixFrame.program⟩

theorem matrix_run (i : Fin 4) (p : Routine) (run : Computes p source (payload i)) :
    Computes (matrix p) source (framed i) := by
  let := p.kDec
  let := p.kFin
  let := p.lFin
  let := p.vFin
  exact run.thenRun p.program MatrixFrame.program (MatrixFrame.computes (cells i))

def a := join ⟨FactorWriter.program false⟩ ⟨WriterHeader.metadata⟩

theorem a_payload : Computes a source (payload 0) := by
  have h (p : Source) : payload 0 p = ((arithmetic p.val).mats (ArithmeticRows.factor false)).flatMap cellBytes ++
      (List.ofFn (wordCell p.val)).flatMap cellBytes := by simp [payload,cells,system,ArithmeticRows.factor]
  rw [funext h]
  exact join_run _ _ (FactorWriter.factor_run false) WriterHeader.metadata_run

theorem b_payload : Computes ⟨FactorWriter.program true⟩ source (payload 1) := FactorWriter.factor_run true

def program (c : Routine) := join ⟨DimensionWriter.header⟩ (join (matrix a) (join
  (matrix ⟨FactorWriter.program true⟩) (join (matrix c) ⟨DimensionWriter.constant (bits [0,4])⟩)))

theorem program_run (c : Routine) (run : Computes c source (payload 2)) :
    Computes (program c) source (fun p => shapeBytes (shape p)) := by
  simp only [serialized]
  exact join_run _ _ DimensionWriter.header_run
    (join_run _ _ (matrix_run 0 _ a_payload) (join_run _ _ (matrix_run 1 _ b_payload)
      (join_run _ _ (matrix_run 2 c run) (DimensionWriter.constant_run source _))))

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ShapeWriter
