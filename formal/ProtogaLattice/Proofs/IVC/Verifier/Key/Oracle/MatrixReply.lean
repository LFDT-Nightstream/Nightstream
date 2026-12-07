import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReader
import ProtogaLattice.Implementation.Machines.Bytecode.ByteFixedPrefix

/-! # Constructing a canonical DR-011 reply from the supplied uniform matrix -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply

open Protocols.IVC BytePipeline ByteProgram IdealDR011 AdaptiveFoldGame.ModuleSISExperiment
open KeyOracleRawMachine (serialize)

structure Call where
  seed : SetupSeed
  entry : Entry
  raw : Stream
  matrix : MatrixInput

def input (p : Call) := (query p.seed p.entry ++ serialize p.raw) ++ KeyOracleMatrixTape.bytes p.matrix
def output (p : Call) := serialize (KeyOracleSimulator.replaceWords p.raw (entries p.matrix p.entry)) ++
  KeyOracleMatrixTape.bytes p.matrix

private theorem raw_size (s : Stream) : (serialize s).length = 672 := by
  rw [serialize,SeededKeyMatrix.uniform_length _ _ 8 (length_wordBytes 8),words,List.length_ofFn]

private def fields := window 757 85 672 (by decide) ++ window 757 73 12 (by decide)
private def frame (p : Call) := query p.seed p.entry ++ serialize p.raw
private def matrixBytes (p : Call) := KeyOracleMatrixTape.bytes p.matrix
private def cell (p : Call) := (KeyOracleReply.coefficients (entries p.matrix p.entry)).flatten
private def addressed (p : Call) := serialize p.raw ++ (KeyOracleMatrixReader.address p.entry ++ matrixBytes p)
private def loaded (p : Call) := serialize p.raw ++ (cell p ++ matrixBytes p)

private theorem prepare : Feasible 201000 1 input addressed := by
  have width (p : Call) : (query p.seed p.entry).length = 85 := by
    rw [query_length,SeededKeyEntry.domain_length]
  have size (p : Call) : (frame p).length = 757 := by simp [frame,width,raw_size]
  have bound : controlSize (machine fields) ≤ 201000 := by
    rw [control_size,fields,List.map_append,List.sum_append,window_nodes,window_nodes]; decide
  have correct (p : Call) : fields.map (eval (registers (frame p) (size p))) =
      serialize p.raw ++ KeyOracleMatrixReader.address p.entry := by
    rw [fields,List.map_append,window_bytes,window_bytes,registers_bytes,frame,List.drop_left' (width p),
      List.take_of_length_le (raw_size _).le]
    congr 1
    let header := setupId.toUTF8.toList ++ List.ofFn p.seed
    have len : header.length = 73 := by simp only [header,List.length_append,SeededKeyEntry.domain_length,List.length_ofFn]
    have alen : (KeyOracleMatrixReader.address p.entry).length = 12 := by
      simp [KeyOracleMatrixReader.address,length_wordBytes]
    change (((header ++ wordBytes 4 p.entry.1.val ++ wordBytes 8 p.entry.2.val ++ serialize p.raw).drop 73).take 12) = _
    rw [List.append_assoc header,List.append_assoc header,List.drop_left' len]
    change ((KeyOracleMatrixReader.address p.entry ++ serialize p.raw).take 12) = _
    exact List.take_left' alen
  have run := feasible fields bound frame matrixBytes _ size correct
  unfold input addressed
  simpa only [List.append_assoc,frame,matrixBytes] using run

private theorem load_matrix : ByteTime.Timed (2290619680+4*672+520) (fun p => 2*KeyOracleMatrixTape.index p.entry+5+2)
    addressed loaded := by
  let m := AfterBytePrefix.program KeyOracleMatrixReader.reader 672
  refine ⟨⟨m⟩,?_,fun p => ?_⟩
  · change controlSize m.tm ≤ _
    unfold m
    rw [AfterBytePrefix.control,KeyOracleMatrixReader.control]
  · have h := AfterBytePrefix.map_time KeyOracleMatrixReader.reader (serialize p.raw)
      (KeyOracleMatrixReader.input (p.matrix,p.entry)) (KeyOracleMatrixReader.output (p.matrix,p.entry)) _
      (KeyOracleMatrixReader.lookup_time (p.matrix,p.entry))
    rw [raw_size] at h
    exact h

private theorem respond : Feasible (24535168+4*1184+4*672+1038) (679+2) loaded output := by
  let args := fun p : Call => (p.raw,entries p.matrix p.entry)
  have run := KeyOracleReplyMachine.feasible_reply.reindex args
  have width (p : Call) : (KeyOracleReplyMachine.input (args p)).length = 1184 := by
    change (serialize p.raw ++ cell p).length = _
    rw [List.length_append,raw_size]
    change 672 + ((KeyOracleReply.coefficients (entries p.matrix p.entry)).flatten).length = _
    rw [← KeyOracleMatrixTape.cell_reply,KeyOracleMatrixTape.cell_size]
  have result := FixedPrefix.feasible run width (fun p => raw_size (KeyOracleSimulator.replaceWords p.raw (entries p.matrix p.entry))) matrixBytes
  simp only [Function.comp_def,KeyOracleReplyMachine.input,List.append_assoc,args] at result
  exact result

theorem timed : ByteTime.Timed 2315367530
    (fun p => 2*KeyOracleMatrixTape.index p.entry+693) input output := by
  have run := ((ByteTime.constant prepare).thenRun load_matrix).thenRun (ByteTime.constant respond)
  exact run.enlarge (fun p => by omega)

theorem canonical_reply : computesWithin 2315367530 input output
    (fun p => 2*KeyOracleMatrixTape.index p.entry+693) := timed.realizes

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReply
