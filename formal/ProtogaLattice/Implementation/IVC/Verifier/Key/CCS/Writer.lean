import ProtogaLattice.Proofs.IVC.Verifier.Key.Preparation
import ProtogaLattice.Proofs.Compiler.Framing.MatrixFrame

/-!
# Framing the pinned package and the selected application's sparse cells into a full key
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCCSWriter

open Turing Protocols.IVC BytePipeline BytePolynomial CompilerModel CompilerCCS
open KeyCCSAssembly KeyPreparation

abbrev Input := BoundedKeyInput

def application (s : Input) (l : Fin 4) := (appCells s.val l).flatMap MatrixReader.cellBytes

noncomputable def pinned (l : Fin 4) := ((Circuit.v1LaneAlone (ℓz:=17) (by decide)).mats l).flatMap MatrixReader.cellBytes

theorem constant_output (bs : List UInt8) : Computes input (fun _ => bs) :=
  ⟨⟨DimensionWriter.constant bs⟩,DimensionWriter.constant_run input bs⟩

theorem package_bytes (s : Input) (l : Fin 4) : ((package s.val).mats l).flatMap MatrixReader.cellBytes = pinned l := by
  simp only [package,FqCCS.padCols,List.flatMap_map,pinned,MatrixReader.cellBytes,Fin.val_castLE]; rfl

theorem matrix_section (l : Fin 4) (write : Computes input (fun s => application s l)) :
    Computes input (fun s => bits (KeyCCSWords.matrixWords s.val l)) := by
  let entries (s : Input) := (package s.val).mats l ++ appCells s.val l
  have raw : Computes input (fun s => (entries s).flatMap MatrixReader.cellBytes) := by
    simp only [entries,List.flatMap_append,package_bytes]
    exact (constant_output (pinned l)).append write
  have enc : Computes (fun s => (entries s).flatMap MatrixReader.cellBytes)
      (fun s => MatrixReader.word (entries s).length ++ (entries s).flatMap MatrixReader.cellBytes) :=
    ⟨⟨MatrixFrame.program⟩,MatrixFrame.computes entries⟩
  have eqn (s : Input) : bits (KeyCCSWords.matrixWords s.val l) =
      MatrixReader.word (entries s).length ++ (entries s).flatMap MatrixReader.cellBytes :=
    (ShapeMatrix.bits_cons ..).trans (congrArg (MatrixReader.word (entries s).length ++ ·) (ShapeMatrix.cell_bytes (entries s)))
  simp only [eqn]
  exact raw.follow enc

theorem ccs_writer (write : ∀ l, Computes input (fun s => application s l)) :
    Computes input (fun s => bits (ccs s)) := by
  have head := fromTime KeyCCSHeader.linear (2*Polynomial.X+49) (by intro s; simp)
  have all := (((((head.append (matrix_section 0 (write 0))).append (matrix_section 1 (write 1))).append
    (matrix_section 2 (write 2))).append (matrix_section 3 (write 3))).append (constant_output (bits [4])))
  have eqn (s : Input) : bits (ccs s) = KeyCCSHeader.output s ++
      bits (KeyCCSWords.matrixWords s.val 0) ++ bits (KeyCCSWords.matrixWords s.val 1) ++
      bits (KeyCCSWords.matrixWords s.val 2) ++ bits (KeyCCSWords.matrixWords s.val 3) ++ bits [4] := by
    rw [ccs,KeyCCSWords.words,show List.finRange 4 = [0,1,2,3] from rfl]
    simp only [List.flatMap_cons,List.flatMap_nil,List.append_nil,bit_append,List.append_assoc,KeyCCSHeader.output,
      KeyCCSHeader.exp,Cols]
  simp only [eqn]
  exact all

theorem key (write : ∀ l, Computes input (fun s => application s l)) :
    ∃ (control : ℕ) (time : Polynomial ℕ), computesWithin control input (fun s => s.val.keyBytes)
      (fun s => time.eval (input s).length) := KeyPreparation.complete (ccs_writer write)

end ProtogaLattice.Exec.IVC.LaneCost.KeyCCSWriter
