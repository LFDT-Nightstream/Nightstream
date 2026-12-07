import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Word
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Preparation
import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Arguments
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts

/-! # Reading the application descriptor from kind-14 experiment arguments -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterDescriptor
open AdaptiveFoldGame Kind14Arguments PhysicalBitProgram Protocols.IVC
open FoldProjectionMachine (frame)

def descriptor := StageProduct.product cells (CanonicalStageWire.list span)
def reader := Expr.frame Expr.input.fst.snd Expr.input.snd

theorem layout (v : Arguments) : reader.eval (encoding.encode v) = descriptor.encode (v.block,v.spans) := by
  change frame (Split.snd (Split.fst (frame (frame _ _) _))) (Split.snd (frame _ _)) = _
  rw [Split.fst_frame,Split.snd_frame,Split.snd_frame]
  rfl

theorem read (bits : List Bool) (s : Kind14History.Submission) (valid : decode bits = some s) :
    ∃ v : Arguments, encoding.encode v = bits ∧ v.check = some s ∧
      reader.eval bits = descriptor.encode (v.block,v.spans) := by
  obtain ⟨v,original,checked⟩ := (decode_iff bits s).mp valid
  exact ⟨v,original,checked,original ▸ layout v⟩

noncomputable def dimensions :=
  let block := Expr.input.snd
  PhysicalOpeningParts.append (.seq block.snd CheckpointParameterWord.word)
    (.seq block.fst.snd CheckpointParameterWord.word)

theorem bounds (v : Arguments) (s : Kind14History.Submission) (checked : v.check = some s) :
    v.block.k < 2^25 ∧ v.block.used < 2^25 ∧ 17 ≤ s.app.logCols ∧ s.app.logCols ≤ 25 := by
  obtain ⟨_,_,expo,block,_⟩ := (check_iff v s).mp checked
  have occupied := LaneCost.FoldProverSetup.occupied_fits (s.key fun _ => 0)
  change Circuit.v1LaneFirstColumn + s.app.block.k ≤ 2^25 at occupied
  rw [block] at occupied
  have fit := ((Circuit.v1LaneFits_room s.app.room _ _).mp s.app.fits).1
  rw [block] at fit
  change Circuit.v1LaneFirstColumn + v.block.k ≤ 2^25 at occupied
  simp only [Circuit.Block.ofCells,List.length_map,List.length_range] at fit
  have lim := Nat.clog_le_of_le_pow occupied
  rw [expo,Arguments.exponent]
  unfold Circuit.v1LaneFirstColumn at occupied
  omega

theorem dimension_words (bs : List Bool) (s : Kind14History.Submission) (valid : decode bs = some s) :
    dimensions.eval bs = seedBits (CompilerModel.bits [s.app.block.k,s.app.block.rows.length]) := by
  obtain ⟨v,rfl,ok⟩ := (decode_iff bs s).mp valid
  obtain ⟨_,_,_,block,_⟩ := (check_iff v s).mp ok
  rw [dimensions,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,Expr.eval.eq_13]
  have k : Expr.input.snd.snd.eval (encoding.encode v) = CanonicalStageWire.nat.encode v.block.k := by
    change Split.snd (Split.snd (frame _ (frame _ _))) = _
    rw [Split.snd_frame,Split.snd_frame]
  have n : Expr.input.snd.fst.snd.eval (encoding.encode v) = CanonicalStageWire.nat.encode v.block.used := by
    change Split.snd (Split.fst (Split.snd (frame _ (frame (frame _ _) _)))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.snd_frame]
  rw [k,n,CheckpointParameterWord.word_eval,CheckpointParameterWord.word_eval,block]
  simp only [Circuit.Block.ofCells,List.length_map,List.length_range]
  have joined : CompilerModel.bits ([v.block.k] ++ [v.block.used]) = CompilerModel.bits [v.block.k] ++ CompilerModel.bits [v.block.used] := List.flatMap_append ..
  exact (List.flatMap_append ..).symm.trans (congrArg seedBits joined.symm)

end ProtogaLattice.Exec.IVC.CheckpointParameterDescriptor
