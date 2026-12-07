import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Cell

/-! # Serializing the full span layout from kind-14 verifier arguments -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterSpans
open AdaptiveFoldGame PhysicalBitProgram Kind14Arguments Protocols.IVC
open FoldProjectionMachine (frame)
open CanonicalStageWire (listBody)

def mark (seen bit : Bool) : Bool × Option Bool :=
  if bit then (true,none) else (false,some seen)

def isField : Span → Bool | .lane => false | .field => true

theorem markers (xs : List Span) :
    PhysicalBitFilter.output mark false (listBody span xs) = xs.map isField := by
  induction xs with
  | nil => rfl
  | cons s xs ih =>
    cases s with
    | lane => exact congrArg (false :: ·) ih
    | field => exact congrArg (true :: ·) ih

def format : CheckpointReverseWriter.Format :=
  ⟨fun b => seedBits [CompilerAig.ascii b,44],[],[]⟩

theorem chunks (xs : List Span) :
    (xs.map isField).flatMap format.chunk = seedBits (CompilerModel.bits (xs.map Span.word)) := by
  induction xs with
  | nil => rfl
  | cons s xs ih =>
    have append : seedBits (CompilerModel.bits [s.word] ++ CompilerModel.bits (xs.map Span.word)) = seedBits (CompilerModel.bits [s.word]) ++ seedBits (CompilerModel.bits (xs.map Span.word)) := List.flatMap_append ..
    cases s <;> rw [List.map_cons,List.flatMap_cons,ih] <;> exact append.symm

noncomputable def words := Expr.seq (CheckpointParameterCell.reverseWith mark .input) (CheckpointReverseWriter.writer format)

theorem body (xs : List Span) : words.eval (listBody span xs) = seedBits (CompilerModel.bits (xs.map Span.word)) := by
  change CheckpointReverseWriter.result format (PhysicalBitFilter.output mark false (listBody span xs)).reverse = _
  rw [markers]
  cases xs with
  | nil => rfl
  | cons s xs =>
    simp only [CheckpointReverseWriter.result,List.isEmpty_reverse,List.isEmpty_map,List.isEmpty_cons,
      Bool.false_eq_true,ite_false,CheckpointReverseWriter.chunks,List.reverse_reverse,format,List.append_nil]
    exact chunks (s::xs)

noncomputable def layout :=
  PhysicalOpeningParts.append (.seq Expr.input.snd.snd CheckpointParameterWord.word)
    (.seq Expr.input.fst.snd.snd words)

theorem checked (bs : List Bool) (s : Kind14History.Submission) (valid : decode bs = some s) :
    layout.eval bs = seedBits (CompilerModel.bits (s.app.spans.length :: s.app.spans.map Span.word)) := by
  obtain ⟨v,rfl,ok⟩ := (decode_iff bs s).mp valid
  obtain ⟨_,_,_,block,spans,_⟩ := (check_iff v s).mp ok
  have fit := ((Circuit.v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).2.2.1
  rw [block,spans] at fit
  change v.spans.length = v.block.k at fit
  have k : Expr.input.snd.snd.eval (encoding.encode v) = CanonicalStageWire.nat.encode v.block.k := by
    change Split.snd (Split.snd (frame _ (frame _ _))) = _
    rw [Split.snd_frame,Split.snd_frame]
  have payload : Expr.input.fst.snd.snd.eval (encoding.encode v) = listBody span v.spans := by
    change Split.snd (Split.snd (Split.fst (frame (frame _ (frame _ _)) _))) = _
    rw [Split.fst_frame,Split.snd_frame,Split.snd_frame]
  simp only [layout,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,k,payload,CheckpointParameterWord.word_eval,body,spans,←fit]
  have joined : CompilerModel.bits ([v.spans.length] ++ v.spans.map Span.word) =
      CompilerModel.bits [v.spans.length] ++ CompilerModel.bits (v.spans.map Span.word) := List.flatMap_append ..
  exact (List.flatMap_append ..).symm.trans (congrArg seedBits joined.symm)

end ProtogaLattice.Exec.IVC.CheckpointParameterSpans
