import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.Encoding
import ProtogaLattice.Proofs.Compiler.Dimensions.Writer
import ProtogaLattice.Proofs.IVC.Scheme.Update.Size

/-!
# Reading the run index and writing its full successor
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput

open Turing Protocols.IVC BytePipeline ByteTime CompilerModel.CompilerCCS
open CompilerModel (bits fieldWords)

attribute [local instance] Circuit.fact_nonSquare_v1

def indexTail (p : ProverInput) :=
  let s := p.state
  bits (fieldWords s.zi ++ fieldWords s.fresh.2) ++ laneAccBytes s.run.acc ++
    RqC.encodeVec s.run.w ++ RqC.encodeVec s.fresh.1 ++ RqC.encodeVec s.w

theorem cons_fields (n : ℕ) (xs ys : List ℕ) (a b c d : List UInt8) :
    bits [n] ++ (bits (xs++ys) ++ a ++ b ++ c ++ d) = bits ((n::xs)++ys) ++ a ++ b ++ c ++ d := by
  simp only [bits,List.cons_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc]

theorem dynamic_index (p : ProverInput) :
    bits [p.state.run.index] ++ indexTail p = dynamic p :=
  cons_fields _ _ _ _ _ _ _

def indexProgram (c : Fin 5) := DimensionWriter.program false c [44]

theorem read_index (c : Fin 5) : BytePolynomial.Computes (fun x : ℕ × List UInt8 => bits [x.1] ++ x.2)
    (fun x => bits [x.1+c.val]) := by
  let src (x : ℕ × List UInt8) := bits [x.1] ++ x.2
  have same (n : ℕ) : bits [n] = MatrixReader.word n := by simp only [bits,MatrixReader.word,CellReader.digits,List.flatMap_cons,List.flatMap_nil,List.append_nil]
  have run (x : ℕ × List UInt8) : Nonempty (TM2OutputsInTime (indexProgram c).tm (src x) (some (bits [x.1+c.val])) (2*(src x).length+4)) := by
    simpa only [src,same,DimensionWriter.skipped,Bool.false_eq_true,ite_false,List.nil_append,MatrixReader.word,indexProgram] using
      DimensionWriter.time false c [44] 0 x.1 x.2
  have t : Timed (controlSize (indexProgram c).tm) (fun x => 2*(src x).length+4) src
      (fun x => bits [x.1+c.val]) := ⟨⟨indexProgram c⟩,le_rfl,run⟩
  exact BytePolynomial.fromTime t (2*Polynomial.X+4) (by intro x; simp [src])

theorem source_index (c : Fin 5) : BytePolynomial.Computes ProverInput.bytes (fun p => bits [p.state.run.index+c.val]) := by
  have t := (read_index c).on (fun p : ProverInput => (p.state.run.index,indexTail p))
  exact remainder.follow (by simpa only [dynamic_index] using t)

theorem index : BytePolynomial.Computes ProverInput.bytes (fun p => bits [p.state.run.index]) := by
  simpa only [Fin.val_zero,Nat.add_zero] using source_index 0

/-- The final word of the actual honest fold output is its unbounded binary successor index. -/
theorem successor : BytePolynomial.Computes ProverInput.bytes (fun p => bits [(p.setup.lane.fold p.state).2.index]) := by
  change BytePolynomial.Computes ProverInput.bytes (fun p => bits [p.state.run.index+1])
  exact source_index 1

theorem output_ends (p : ProverInput) :
    (bits [(p.setup.lane.fold p.state).2.index]).IsSuffix p.output := by
  unfold ProverInput.output
  exact List.suffix_append ..

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput
