import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Spans.Machine
import ProtogaLattice.Implementation.IVC.Verifier.Key.Words.Stream
import ProtogaLattice.Implementation.Machines.Bytecode.ByteFixedPrefix

/-! # A common machine for a stream of variable-width F′ fields
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanStream
open Protocols.IVC Turing BytePipeline AdaptiveWitnessStream FreshColumnMachine
open CompilerModel.CompilerCCS Circuit

def branch (n : ℕ) := Compiled.ofProgram (FixedPrefix.program (AdaptiveSpanMachine.compiled n).body (8*n) 64)
def tagged := (branch 1).choice (branch 41)
def mapped := Compiled.ofProgram (PrefixMap.program tagged.body 64)

variable (a : Application) (s : List UInt8) (x : FreshColumnBatch.Pair)
def input (j : Fin a.spans.length) := UInt8.ofNat (a.spans.get j).word :: columnBytes a (column a j) (.inl x)
def output (j : Fin a.spans.length) := FieldMachine.packed (((a.relation s).read x.2).1.witness (index a j))

theorem prefix_time (j : Fin a.spans.length) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime tagged.body.tm (input a x j ++ tail) (some (output a s x j ++ tail)) 133) := by
  let c := column a j
  let bs := columnBytes a c (.inl x)
  have run := decoder_time a c s x.1 x.2
  have canonical := FreshStateWitness.witness_read a s x (index a j)
  change _ = (a.lane s).lay.decodeAt x.2 c at canonical
  have width : bs.length = 8 * (a.spans.get j).width 41 := by
    rw [show bs = words (digits a c x.2) from column_words ..]
    unfold words
    rw [length_flatten_ofFn _ (fun _ => length_wordBytes ..),Nat.mul_comm,column_width]
    rfl
  have step := FixedPrefix.time (decoder a c) bs _ tail 129 run
  rw [width,show (FieldMachine.packed ((a.lane s).lay.decodeAt x.2 c)).length = 64 from List.length_ofFn] at step
  unfold decoder at step
  have nz : c ≠ fun _ => false := nonzero a j
  have w : (FreshColumnRead.layout a).span.width c = (a.spans.get j).width 41 := column_width a j
  rw [decide_eq_false nz,w] at step
  unfold input output
  rw [canonical]
  generalize h : a.spans.get j = sp at step ⊢
  cases sp with
  | lane =>
    exact ByteChoice.choose_left _ _ _ _ _ step
  | field =>
    exact ByteChoice.choose_right _ _ _ _ _ step

theorem stream_time (js : List (Fin a.spans.length)) :
    Nonempty (TM2OutputsInTime mapped.body.tm (js.flatMap (input a x))
      (some (js.flatMap (output a s x))) (199*js.length+2)) := by
  have r := PrefixMap.time tagged.body 64 133 (input a x) (output a s x)
    (fun _ => by simp [input]) (fun _ => List.length_ofFn) (prefix_time a s x) js
  have len : (js.flatMap (output a s x)).length = js.length*64 :=
    LaneCost.SeededKeyMatrix.uniform_length _ _ 64 fun _ => List.length_ofFn
  rwa [len,show js.length*(133+2)+js.length*64+2 = 199*js.length+2 by omega] at r

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanStream
