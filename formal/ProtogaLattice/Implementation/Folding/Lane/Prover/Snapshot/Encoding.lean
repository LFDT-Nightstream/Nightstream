import ProtogaLattice.Implementation.Folding.Lane.Prover.Context.Codec
import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.IndexSemantics
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Prefix

/-!
# A bounded input for the fixed part of the honest prover output
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSnapshot

open Turing Protocols.IVC BytePipeline BytePolynomial CompilerModel CompilerCCS FoldProverInput

def skipIndex := { KeyInputLayout.first with main := true }

theorem tail_writer : Computes ProverInput.bytes indexTail := by
  apply remainder.follow
  refine ⟨⟨skipIndex⟩,Polynomial.X,fun p => ?_⟩
  rw [Polynomial.eval_X,← dynamic_index]
  let digits := CellReader.digits p.state.run.index
  let tail := indexTail p
  have bytes : bits [p.state.run.index] ++ tail = digits ++ 44::tail := by simp [bits,digits,CellReader.digits]
  rw [bytes]
  have next := KeyInputLayout.until_comma digits tail (CellReader.comma_not_mem _)
  have start : initList skipIndex.tm (digits++44::tail) = KeyInputLayout.fcfg (digits++44::tail) := by
    congr 1
  refine ⟨{steps := digits.length+1, steps_le_m := by simp, evals_in_steps := ?_}⟩
  change (flip bind skipIndex.tm.step)^[digits.length+1] (some (initList skipIndex.tm (digits++44::tail))) = some (haltList skipIndex.tm tail)
  rw [start]
  exact next

def bytes (p : ProverInput) :=
  List.ofFn p.setup.seed ++ (p.setup.lane.pp ++ (wordBytes 8 p.state.run.index ++
    (indexTail p ++ FoldProverContext.record p.setup)))

theorem writer : Computes ProverInput.bytes bytes := by
  have seed := setup.follow (FoldProverSetupDigest.seed.on ProverInput.setup)
  have data := setup.follow (FoldProverContext.record_writer.on ProverInput.setup)
  exact seed.append (FoldProverSetupDigest.prover_digest.append (IndexBytes.absorbed_index.append (tail_writer.append data)))

theorem tail_size (p : ProverInput) : (indexTail p).length ≤ 536896220 := by
  have width : (fieldWords p.state.zi ++ fieldWords p.state.fresh.2).length = 12 := by
    simp only [fieldWords,List.length_append,List.length_map,List.length_ofFn]; rfl
  have field (x : ℕ) (h : x ∈ fieldWords p.state.zi ++ fieldWords p.state.fresh.2) : x < 2^64 := by
    rcases List.mem_append.mp h with h|h <;> obtain ⟨v,_,rfl⟩ := List.mem_map.mp h <;> exact v.isLt.trans_le (by decide)
  have head := VerifierWireSize.words_length _ 64 (by decide) field
  rw [width] at head
  have acc : (laneAccBytes p.state.run.acc).length = 15824 := by rw [accumulator_size]
  have left : (RqC.encodeVec p.state.run.w).length = 268435456 := by rw [RqC.length_encodeVec]; decide
  have right : (RqC.encodeVec p.state.w).length = 268435456 := by rw [RqC.length_encodeVec]; decide
  have fresh : (RqC.encodeVec p.state.fresh.1).length = 8704 := by rw [RqC.length_encodeVec]
  simp only [indexTail,List.length_append,acc,left,right,fresh]
  omega

def bound := 32+32+8+536896220+8+65*(26+12*2^50+2^25)

theorem size (p : ProverInput) : (bytes p).length ≤ bound := by
  have tail := tail_size p
  have setup := FoldProverContext.record_size p.setup
  simp only [bytes,bound,List.length_append,List.length_ofFn,VerifierWireSize.digest_length,length_wordBytes]
  omega

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSnapshot
