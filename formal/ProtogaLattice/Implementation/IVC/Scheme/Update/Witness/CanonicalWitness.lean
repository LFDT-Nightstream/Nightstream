import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Machine
import ProtogaLattice.Implementation.Machines.Bytecode.ReadPrefix

/-! # Computing every canonical F′ witness field from the opening and setup request
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveWitnessMachine
open AdaptiveSpanDecode
open Turing Protocols.IVC BytePipeline LaneCost LaneCost.BytePolynomial FreshColumnMachine
open CompilerModel.CompilerCCS AdaptiveWitnessStream AdaptiveUpdateFields

def takeProgram (n : ℕ) : Program Bool (ReadPrefix.Label n) (Option UInt8) :=
  ⟨false,(ReadPrefix.machine n).main,none,(ReadPrefix.machine n).m⟩

theorem take_program {α : Type} (src : α → List UInt8) (n : ℕ) :
    Computes src (fun x => (src x).take n) := by
  refine ⟨⟨takeProgram n⟩,Polynomial.C (2*n+3)+Polynomial.X,fun x => ?_⟩
  rw [Polynomial.eval_add,Polynomial.eval_C,Polynomial.eval_X]
  apply weaken (ReadPrefix.take_cost n (src x))
  omega

theorem column_slice (t : Application) (c : Fin t.logCols → Bool) :
    Computes bytes (fun v => columnBytes t c (.inl v.2)) := by
  let off := FreshColumnRead.start t c / 8
  let size := 8*(FreshColumnRead.layout t).span.width c
  have h := (drop_program bytes off).follow (take_program (fun v => (bytes v).drop off) size)
  have eqn (v : Input) : ((bytes v).drop off).take size = columnBytes t c (.inl v.2) := by
    let bs := openingBytes (.inl v.2)
    have len : ((bs.drop off).take size).length = size := by
      change (columnBytes t c (.inl v.2)).length = _
      rw [column_words]
      unfold FreshColumnMachine.words
      rw [length_flatten_ofFn _ (fun _ => length_wordBytes ..),Nat.mul_comm]
    rw [List.length_take] at len
    by_cases zero : size = 0
    · change ((bs ++ v.1.bytes).drop off).take size = (bs.drop off).take size
      simp [zero]
    have pos : 0 < size := Nat.pos_of_ne_zero zero
    have first : off ≤ bs.length := by rw [List.length_drop] at len; omega
    have fits : size ≤ (bs.drop off).length := by omega
    change ((bs ++ v.1.bytes).drop off).take size = (bs.drop off).take size
    rw [List.drop_append,Nat.sub_eq_zero_of_le first,List.drop_zero,List.take_append_of_le_length fits]
  exact (funext eqn) ▸ h

theorem fixed_field (t : Application) (c : Fin t.logCols → Bool) :
    Computes bytes (fun v => FieldMachine.packed ((t.lane []).lay.decodeAt v.2.2 c)) := by
  refine (column_slice t c).follow ?_
  refine ⟨⟨decoder t c⟩,Polynomial.C 129,fun v => ?_⟩
  rw [Polynomial.eval_C]
  exact decoder_time t c [] v.2.1 v.2.2

def fixedValue (i : Fin 4) (v : Input) :=
  ((reference.relation []).read v.2.2).1.witness (prefixIndex reference i)

theorem prefix_field (i : Fin 4) : Computes bytes (fun v => FieldMachine.packed (fixedValue i v)) := by
  let c := FreshStateWitness.column reference (FreshStateWitness.witnessPos reference (prefixIndex reference i))
  have eqn (v : Input) : fixedValue i v = (reference.lane []).lay.decodeAt v.2.2 c :=
    FreshStateWitness.witness_read ..
  exact (funext fun v => congrArg FieldMachine.packed (eqn v)).symm ▸ fixed_field reference c

def priorFields (v : Input) := List.ofFn (fun i => fixedValue i v)

theorem prefix_stream : Computes bytes (fun v => (priorFields v).flatMap FieldMachine.packed) := by
  have part (is : List (Fin 4)) : Computes bytes (fun v => is.flatMap fun i => FieldMachine.packed (fixedValue i v)) := by
    induction is with
    | nil => exact ⟨⟨DimensionWriter.constant []⟩,DimensionWriter.constant_run bytes []⟩
    | cons i is ih => exact (prefix_field i).append ih
  simpa only [priorFields,List.ofFn_eq_map,List.flatMap_map,Function.comp_def] using part (List.finRange 4)

theorem all_fields (v : Input) : priorFields v ++ fields v =
    List.ofFn (((v.1.app.relation (List.ofFn v.1.seed)).read v.2.2).1.witness) := by
  let a := v.1.app
  let s := List.ofFn v.1.seed
  change _ = List.ofFn (((a.relation s).read v.2.2).1.witness)
  rw [←full reference a s v.2]
  apply congrArg (priorFields v ++ ·)
  apply List.ext_getElem?
  intro i
  by_cases h : i < a.spans.length
  · change (List.ofFn _)[i]? = _
    rw [List.getElem?_ofFn,dite_eq_left h]
    exact (field a s v.2 ⟨i,h⟩).symm
  · change (List.ofFn (n:=a.spans.length) _)[i]? = _
    rw [List.getElem?_eq_none (by simp; omega),List.getElem?_eq_none (by rw [length_scan]; omega)]

def canonicalFields (v : Input) := List.ofFn (((v.1.app.relation (List.ofFn v.1.seed)).read v.2.2).1.witness)

theorem complete_packed : Computes bytes (fun v => (canonicalFields v).flatMap FieldMachine.packed) := by
  have h := prefix_stream.append packed_fields
  have eqn (v : Input) : (priorFields v).flatMap FieldMachine.packed ++ (fields v).flatMap FieldMachine.packed =
      (canonicalFields v).flatMap FieldMachine.packed := by rw [←List.flatMap_append,all_fields]; rfl
  exact (funext eqn) ▸ h

theorem wire_bits (v : Input) : seedBits (Duplex.bytesOfElems (canonicalFields v)) =
    (CanonicalStageWire.witness v.1.app (List.ofFn v.1.seed)).encode
      (((v.1.app.relation (List.ofFn v.1.seed)).read v.2.2).1.witness) := by
  have wireEq := AdaptiveWitnessStream.encoded reference v.1.app (List.ofFn v.1.seed) v.2
  rw [AdaptiveWitnessStream.witnessBytes,full] at wireEq
  exact wireEq


end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveWitnessMachine
