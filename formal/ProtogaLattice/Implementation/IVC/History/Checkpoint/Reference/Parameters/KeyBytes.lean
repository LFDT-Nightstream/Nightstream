import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Exponent
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Rows
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Spans

/-! # Reassembling the deployed key request from its checked argument fields -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterRows
open AdaptiveFoldGame Kind14Arguments Kind14History
theorem key_bytes (v : Arguments) (s : Submission) (ok : v.check = some s) (z : Seed) :
    seedBits (List.ofFn z) ++ CheckpointParameterExponent.header.eval (encoding.encode v) ++
    seedBits (CompilerModel.bits (emitRows 0 v.block.mats v.block.used)) ++
    CheckpointParameterSpans.layout.eval (encoding.encode v) = seedBits ((s.key z).bytes) := by
  have valid := (decode_iff (encoding.encode v) s).mpr ⟨v,rfl,ok⟩
  obtain ⟨_,wf,_,block,_⟩ := (check_iff v s).mp ok
  rw [CheckpointParameterExponent.header_words _ _ valid,CheckpointParameterSpans.checked _ _ valid,
    block_words _ wf,← block]
  simp only [Submission.key,LaneCost.KeyInput.bytes,CompilerModel.bits,List.flatMap_append,seedBits,List.append_assoc]
end ProtogaLattice.Exec.IVC.CheckpointParameterRows
