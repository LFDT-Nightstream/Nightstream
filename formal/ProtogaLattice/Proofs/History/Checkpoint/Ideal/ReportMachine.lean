import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportSize

/-! # Physical projections of the seeded kernel and accumulator collision from a tagged report -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open PhysicalBitProgram PhysicalOpeningParts FramedStateHash KeyedAccumulatorBreak
open FoldProjectionMachine (frame)
local notation "pack" => CheckpointPhysicalReport.encode

def paddingBits : List Bool :=
  let word := ClearProofCodec.coefficient (q := Q) (by decide)
  let state := word.vector 4
  let zeros : FramedStateHash.Words := fun _ => ⟨0, by decide⟩
  seedBits (word.encode ⟨0,by decide⟩ ++ state.encode zeros ++ state.encode zeros)

theorem tail_bits (x : Acc) : seedBits (tailBytes x) = paddingBits ++ accBits x := by
  unfold tailBytes paddingBits accBits
  simp only [seedBits,List.flatMap_append]
  rfl

noncomputable def kernelReader : Expr := .choice Expr.input.snd (breakBody Expr.input.snd) (.const [])

noncomputable def digestReader : Expr :=
  let bs := Expr.input.snd
  let body := breakBody bs
  let field := fun x => append Expr.input.fst (append (.const paddingBits) x)
  let out := append (field (take accWidth body)) (field (drop accWidth body))
  .choice bs (.const []) (.choice (.equal bs (.const [])) (.const []) out)

noncomputable def packedReport (a : Application) (seed : List UInt8) (wire : Option (List UInt8)) :=
  frame (ComputedRecursiveUpdate.keyBits a seed) (rawReport wire)

variable (a : Application) (seed : List UInt8)

theorem kernel_read (e : Option (ReturnProof a seed)) :
    kernelReader.eval (packedReport a seed (reportBytes e)) = msisVectorOutput (reportBytes e) := by
  unfold reportBytes
  split
  next z =>
    have tag : (seedBits [1]).length = 8 := by rw [seedBits_length]; rfl
    simp only [kernelReader,breakBody,drop,Expr.eval,packedReport,Split.snd_frame,msisVectorOutput,
      Option.bind_some,decode_encode,kernel_bits]
    have bit : (seedBits [1] ++ vecBytes z).headD false = true := rfl
    rw [ite_eq_left bit,← tag,List.drop_left]
    exact Eq.refl (vecBytes z)
  next f g =>
    simp only [kernelReader,Expr.eval,packedReport,Split.snd_frame,msisVectorOutput,Option.bind_some,
      decode_encode,digest_bits]
    rfl
  next =>
    simp only [kernelReader,Expr.eval,packedReport,Split.snd_frame]
    rfl

theorem digest_read (e : Option (ReturnProof a seed)) :
    digestReader.eval (packedReport a seed (reportBytes e)) = digestBits a seed (reportBytes e) := by
  unfold reportBytes
  split
  next z =>
    simp only [digestReader,Expr.eval,packedReport,Split.snd_frame,digestBits,Option.bind_some,
      decode_encode,kernel_bits]
    rfl
  next f g =>
    have tag : (rawReport (some (pack (.digest f.running g.running)))).headD false = false := rfl
    have nonempty : rawReport (some (pack (.digest f.running g.running))) ≠ [] := by
      rw [digest_bits]
      exact List.cons_ne_nil _ _
    have parts := digest_split f.running g.running
    simp only [digestReader,Expr.eval,packedReport,Split.snd_frame,Split.fst_frame,tag,nonempty,
      decide_false,List.headD_cons,ite_false,Bool.false_eq_true,append_eval,take,drop,breakBody,
      parts.1,parts.2,digestBits,Option.bind_some,decode_encode]
    simp only [payload,LaneAccCodec.Fixed.pair,fields_recordOf,ComputedRecursiveUpdate.keyBits]
    have cat (u v : List UInt8) : seedBits (u ++ v) = seedBits u ++ seedBits v := List.flatMap_append
    simp only [cat,tail_bits,List.append_assoc]
  next =>
    simp only [digestReader,Expr.eval,packedReport,Split.snd_frame]
    rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
