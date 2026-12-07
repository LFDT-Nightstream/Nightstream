import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.DigitArithmetic
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.ColumnRead
import ProtogaLattice.Implementation.Machines.Bytecode.CountedWindow

/-!
# Computing one recursive column from a canonical successful opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshColumnMachine

open Protocols.IVC Turing CompilerModel CompilerModel.CompilerCCS CompilerAig FreshDigitArithmetic
open LaneCost.ByteProgram

def unpackBit {n : ℕ} (i : Fin n) (j : Fin 64) : Expr (8*n) :=
  .unary (fun byte => ascii (byte.toBitVec.getLsbD (j.val%8)))
    (.reg ⟨8*i.val+j.val/8,by have := i.isLt; have := j.isLt; omega⟩)

def unpacked (n : ℕ) (constant : Bool) : List (Expr (8*n)) :=
  if constant then (FieldMachine.packed 1).map .const else
    (FieldMachine.packed 0).map .const ++
      (List.ofFn (fun i : Fin n => List.ofFn (fun j : Fin 64 => unpackBit i j))).reverse.flatten

def unpackProgram (n : ℕ) (constant : Bool) : BytePipeline.Program (StackId (8*n)) Unit UInt8 :=
  ⟨.inr false,(),0,(LaneCost.ByteProgram.machine (unpacked n constant)).m⟩

def words {n : ℕ} (digits : Fin n → F) := (List.ofFn fun i => wordBytes 8 (digits i).val).flatten

theorem byte_at {n : ℕ} (digits : Fin n → F) (i : Fin n) (j : Fin 64) :
    (words digits)[8*i.val+j.val/8]? = some (UInt8.ofNat ((digits i).val / 256^(j.val/8))) := by
  rw [Nat.mul_comm 8]
  exact (getElem?_flatten_ofFn (fun k => wordBytes 8 (digits k).val) (fun _ => length_wordBytes ..) i
    (by have := j.isLt; omega : j.val/8 < 8)).trans (getElem?_wordBytes _ (by have := j.isLt; omega))

theorem unpacked_digit {n : ℕ} (digits : Fin n → F) (r : Fin (8*n) → UInt8)
    (eq : List.ofFn r = words digits) (i : Fin n) :
    (List.ofFn fun j : Fin 64 => unpackBit i j).map (eval r) = FieldMachine.packed (digits i) := by
  rw [List.map_ofFn,FieldMachine.packed]
  apply congrArg List.ofFn
  funext j
  have p : 8*i.val+j.val/8 < 8*n := by have := i.isLt; have := j.isLt; omega
  have get := byte_at digits i j
  rw [← eq,List.getElem?_ofFn, dite_eq_left p] at get
  change ascii ((r ⟨_,p⟩).toBitVec.getLsbD (j.val%8)) = _
  rw [Option.some.inj get]
  apply congrArg ascii
  change (BitVec.ofNat 8 ((digits i).val / 256^(j.val/8))).getLsbD (j.val%8) = _
  rw [BitVec.getLsbD_ofNat,decide_eq_true (Nat.mod_lt _ (by decide : 0 < 8)),Bool.true_and,
      show (256:ℕ)^(j.val/8) = 2^(8*(j.val/8)) by rw [pow_mul]; rfl,Nat.testBit_div_two_pow,
      Nat.mod_add_div]

theorem unpack_time {n : ℕ} (digits : Fin n → F) (constant : Bool) :
    Nonempty (TM2OutputsInTime (unpackProgram n constant).tm (words digits)
      (some (if constant then FieldMachine.packed 1 else FieldMachine.packed 0 ++
        (List.ofFn digits).reverse.flatMap FieldMachine.packed)) 1) := by
  have len : (words digits).length = 8*n := by
    rw [words,length_flatten_ofFn _ (fun _ => length_wordBytes ..),Nat.mul_comm]
  let r (i : Fin (8*n)) := (words digits)[i.val]'(by rw [len]; exact i.isLt)
  have eq : List.ofFn r = words digits := by apply List.ext_getElem; simp [len]; intros; simp [r]
  have ran := LaneCost.ByteProgram.steps (unpacked n constant) r []
  rw [eq,List.append_nil,List.append_nil] at ran
  have output : (unpacked n constant).map (eval r) = if constant then FieldMachine.packed 1 else
      FieldMachine.packed 0 ++ (List.ofFn digits).reverse.flatMap FieldMachine.packed := by
    cases constant <;> simp only [unpacked,Bool.false_eq_true,ite_false,ite_true,List.map_append,
      List.map_map,Function.comp_def,eval,List.map_flatten,List.map_reverse,List.map_ofFn,
      List.flatMap_def,unpacked_digit digits r eq] <;> simp
  rw [output] at ran
  exact ⟨{steps := 1,steps_le_m := le_rfl,evals_in_steps := ran}⟩

def columnBytes (a : Application) (c : Fin a.logCols → Bool) (o : Opening (2^19)) :=
  ((openingBytes o).drop (FreshColumnRead.start a c / 8)).take (8*((FreshColumnRead.layout a).span.width c))

theorem column_bits (a : Application) (c : Fin a.logCols → Bool) (o : Opening (2^19)) :
    seedBits (columnBytes a c o) = FreshColumnRead.packed a c o := by
  unfold columnBytes FreshColumnRead.packed
  rw [← FreshCoefficientRead.bitWindow]
  change ((seedBits (openingBytes o)).drop _).take _ = ((seedBits (openingBytes o)).drop _).take _
  rw [show 8*(FreshColumnRead.start a c/8) = FreshColumnRead.start a c by
    unfold FreshColumnRead.start PhysicalOpeningParts.vectorBits
    omega,show 8*(8*((FreshColumnRead.layout a).span.width c)) = FreshColumnRead.width a c by
    unfold FreshColumnRead.width
    omega]

def digits (a : Application) (c : Fin a.logCols → Bool) (w : WitnessVector (2^19))
    (i : Fin ((FreshColumnRead.layout a).span.width c)) : F :=
  let pos := (FreshColumnRead.layout a).span.lane ⟨c,i⟩
  (w pos.1).coeff pos.2

theorem column_words (a : Application) (c : Fin a.logCols → Bool) (W w : WitnessVector (2^19)) :
    columnBytes a c (.inl (W,w)) = words (digits a c w) := by
  let bs := columnBytes a c (.inl (W,w))
  let n := (FreshColumnRead.layout a).span.width c
  have size : bs.length ≤ 8*n := List.length_take_le ..
  have word (i : Fin n) : (bs.drop (8*i.val)).take 8 = wordBytes 8 (digits a c w i).val := by
    have eq := FreshColumnRead.digit_window a c (.inl (W,w)) i
    rw [← column_bits] at eq
    have bits := FreshCoefficientRead.bitWindow bs (8*i.val) 8
    rw [show 8*(8*i.val) = 64*i.val by omega] at bits
    have same := congrArg readOctets (bits.symm.trans eq)
    simpa only [digits,readOctets_seedBits,FreshCoefficientRead.field,Option.some.injEq] using same
  apply List.ext_getElem?
  intro k
  by_cases valid : k < 8*n
  · let i : Fin n := ⟨k/8,by omega⟩
    have h := congrArg (fun l : List UInt8 => l[k%8]?) (word i)
    simp only [List.getElem?_take,ite_eq_left (Nat.mod_lt _ (by decide : 0<8)),List.getElem?_drop] at h
    have off : 8*i.val+k%8 = k := Nat.div_add_mod ..
    have right := getElem?_flatten_ofFn (fun j => wordBytes 8 (digits a c w j).val) (fun _ => length_wordBytes ..)
      i (Nat.mod_lt k (by decide : 0<8))
    rw [Nat.mul_comm i.val,off] at right
    rw [off] at h
    exact h.trans right.symm
  · change bs[k]? = _
    rw [List.getElem?_eq_none (by omega : bs.length ≤ k),List.getElem?_eq_none (by
      rw [words,length_flatten_ofFn _ (fun _ => length_wordBytes ..)]; omega)]

attribute [local instance] Circuit.fact_nonSquare_v1

def decoder (a : Application) (c : Fin a.logCols → Bool) :=
  BytePipeline.thenRun (unpackProgram ((FreshColumnRead.layout a).span.width c) (decide (c = fun _ => false)))
    (BytePipeline.BlockFold.program program 64 64)

theorem decoder_time (a : Application) (c : Fin a.logCols → Bool) (seed : List UInt8) (W w : WitnessVector (2^19)) :
    Nonempty (TM2OutputsInTime (decoder a c).tm (columnBytes a c (.inl (W,w)))
      (some (FieldMachine.packed ((a.lane seed).lay.decodeAt w c))) 129) := by
  rw [column_words]
  unfold decoder LaneLayoutC.decodeAt
  by_cases h : c = fun _ => false
  · rw [ite_eq_left h,decide_eq_true h]
    have first := unpack_time (digits a c w) true
    have second := fold [] 1
    simp only [List.flatMap_nil,List.append_nil,List.foldl_nil,List.length_nil,Nat.zero_mul,Nat.zero_add] at second
    obtain ⟨run⟩ := BytePipeline.thenRun_time _ _ _ _ _ _ _ first second
    exact ⟨{run with steps_le_m := run.steps_le_m.trans (by decide)}⟩
  · rw [ite_eq_right h,decide_eq_false h]
    have first := unpack_time (digits a c w) false
    simp only [Bool.false_eq_true] at first
    have second := fold (List.ofFn (digits a c w)).reverse 0
    rw [radix] at second
    obtain ⟨run⟩ := BytePipeline.thenRun_time _ _ _ _ _ _ _ first second
    have width := FreshColumnRead.width_bound a c
    unfold FreshColumnRead.width at width
    have le := run.steps_le_m
    simp only [List.length_reverse,List.length_ofFn] at le
    exact ⟨{run with steps_le_m := by omega}⟩

theorem unpack_control (n : ℕ) (flag : Bool) (fits : n ≤ 41) :
    controlSize (unpackProgram n flag).tm ≤ 94381 := by
  change controlSize (LaneCost.ByteProgram.machine _) ≤ _
  rw [control_size]
  let weight (l : List (Expr (8*n))) := (l.map (fun e => nodes e+1)).sum
  have constants (v : F) : weight ((FieldMachine.packed v).map .const) = 128 := by
    simp only [weight,FieldMachine.packed,List.map_ofFn,Function.comp_def,nodes,List.ofFn_const,List.sum_replicate_nat]
  have per (i : Fin n) : weight (List.ofFn (fun j : Fin 64 => unpackBit i j)) = 192 := by
    simp only [weight,List.map_ofFn,Function.comp_def,unpackBit,nodes,List.ofFn_const,List.sum_replicate_nat]
  have flat (ls : List (List (Expr (8*n)))) : weight ls.flatten = (ls.map weight).sum := by
    induction ls with
    | nil => rfl
    | cons x xs ih => simpa only [List.flatten_cons,List.map_cons,List.sum_cons,weight,List.map_append,List.sum_append]
        using congrArg (weight x + ·) ih
  have body : weight ((List.ofFn (fun i : Fin n => List.ofFn (fun j : Fin 64 => unpackBit i j))).reverse.flatten) = n*192 := by
    rw [flat,List.map_reverse,List.sum_reverse,List.map_ofFn]
    simp only [Function.comp_def,per,List.ofFn_const,List.sum_replicate_nat]
  change _ + weight _ ≤ _
  cases flag
  · change _ + weight (_ ++ _) ≤ _
    have add (xs ys : List (Expr (8*n))) : weight (xs++ys) = weight xs + weight ys := by
      simp only [weight,List.map_append,List.sum_append]
    rw [add,constants,body]; omega
  · change _ + weight ((FieldMachine.packed 1).map .const) ≤ _
    rw [constants]; omega

abbrev openingSize := 1 + 2*(2^19*512)

theorem opening_length (W w : WitnessVector (2^19)) : (openingBytes (.inl (W,w))).length = openingSize := by
  have size {n : ℕ} (running fresh : WitnessVector n) :
      (openingBytes (.inl (running,fresh))).length = 1 + 2*(n*512) := by
    simp only [openingBytes,List.length_append,List.length_cons,RqC.length_encodeVec]
    omega
  exact size W w

def reader (a : Application) (c : Fin a.logCols → Bool) :=
  BytePipeline.CountedWindow.windowProgram openingSize (FreshColumnRead.start a c / 8) (8*((FreshColumnRead.layout a).span.width c))

def fullProgram (a : Application) (c : Fin a.logCols → Bool) := BytePipeline.thenRun (reader a c) (decoder a c)

set_option synthInstance.maxSize 1024 in
def machine (a : Application) (c : Fin a.logCols → Bool) := (fullProgram a c).tm

set_option synthInstance.maxSize 1024 in
theorem full_time (a : Application) (c : Fin a.logCols → Bool) (seed : List UInt8) (W w : WitnessVector (2^19)) :
    Nonempty (TM2OutputsInTime (machine a c) (openingBytes (.inl (W,w)))
      (some (FieldMachine.packed ((a.lane seed).lay.decodeAt w c))) 524425) := by
  have first := BytePipeline.CountedWindow.window_time _ (FreshColumnRead.start a c / 8)
    (8*((FreshColumnRead.layout a).span.width c)) _ (opening_length W w)
  exact BytePipeline.thenRun_time _ _ _ _ _ _ _ first (decoder_time a c seed W w)

set_option synthInstance.maxSize 1024 in
theorem full_control (a : Application) (c : Fin a.logCols → Bool) :
    controlSize (machine a c) ≤ controlSize FreshDigitArithmetic.program.tm + 626951 := by
  let n := (FreshColumnRead.layout a).span.width c
  have width := FreshColumnRead.width_bound a c
  have fits : n ≤ 41 := by change 64*n ≤ 2624 at width; omega
  have read := BytePipeline.CountedWindow.window_control openingSize (FreshColumnRead.start a c / 8) (8*n)
  have arithmetic := BytePipeline.thenRun_control (unpackProgram n (decide (c = fun _ => false)))
    (BytePipeline.BlockFold.program FreshDigitArithmetic.program 64 64)
  have unpack := unpack_control n (decide (c = fun _ => false)) fits
  rw [FreshDigitArithmetic.column_control] at arithmetic
  have all := BytePipeline.thenRun_control (reader a c) (decoder a c)
  change controlSize (reader a c).tm ≤ 524288 + 4*(8*n)+5148 at read
  change controlSize (decoder a c).tm ≤ _ at arithmetic
  change controlSize (machine a c) ≤ _ at all
  omega

theorem computes (a : Application) (c : Fin a.logCols → Bool) (seed : List UInt8) :
    LaneCost.computesWithin (controlSize FreshDigitArithmetic.program.tm + 626951)
      (fun p : WitnessVector (2^19) × WitnessVector (2^19) => openingBytes (.inl p))
      (fun p => FieldMachine.packed ((a.lane seed).lay.decodeAt p.2 c)) (fun _ => 524425) := by
  refine ⟨⟨machine a c,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),full_control a c,?_⟩
  intro p
  change Nonempty (TM2OutputsInTime (machine a c) ((openingBytes (.inl p)).map id)
    (some ((FieldMachine.packed ((a.lane seed).lay.decodeAt p.2 c)).map id)) 524425)
  erw [List.map_id,List.map_id]
  exact full_time a c seed p.1 p.2

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshColumnMachine
