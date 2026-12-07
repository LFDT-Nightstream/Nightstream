import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Magnitude
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.Counter

/-! # Centering a canonical eight-byte v1 coefficient for the Paper 2 scalar writer -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter

open Turing Protocols.IVC AdaptiveFoldGame BytePipeline.BlockMap
open PhysicalBitFilter (Stack)

private abbrev Γ : Stack → Type
  | .input => Option Bool
  | .saved => Bool × Bool
  | .out => Bool
private abbrev Reg := Bool × Bool × Bool
private abbrev Code := TM2.Stmt Γ Unit Reg
private abbrev Word := BitVec 64
private def modulus : Word := BitVec.ofNatLT Params.v1Modulus (by decide)
private def half : Word := BitVec.ofNatLT (Params.v1Modulus/2) (by decide)
private def initial : Reg := (true,true,false)

private def mem (xs : List (Option Bool)) (saved : List (Bool × Bool)) (out : List Bool) : ∀ k, List (Γ k)
  | .input => xs | .saved => saved | .out => out

private theorem updIn (xs ys saved out) : Function.update (mem xs saved out) .input ys = mem ys saved out := by funext k; cases k <;> rfl
private theorem updSaved (xs saved pending out) : Function.update (mem xs saved out) .saved pending = mem xs pending out := by funext k; cases k <;> rfl
private theorem updOut (xs saved out bytes) : Function.update (mem xs saved out) .out bytes = mem xs saved bytes := by funext k; cases k <;> rfl

private def scan (i : ℕ) : ℕ → Code → Code
  | 0,tail => tail
  | n+1,tail => .pop .input (fun v x => (v.1,v.2.1,x.join.getD false))
      (.push .saved (fun v => (v.2.2,modulus.getLsbD i ^^ ((!v.2.2) ^^ v.1)))
        (.load (fun v => (Bool.atLeastTwo (modulus.getLsbD i) (!v.2.2) v.1,
          Bool.atLeastTwo (half.getLsbD i) (!v.2.2) v.2.1,false)) (scan (i+1) n tail)))

private def select (nonneg : Bool) (p : Bool × Bool) := if nonneg then p.1 else p.2

private def drain (next : Code) : ℕ → Code
  | 0 => .push .out (fun v => !v.2.1) (.load (fun _ => initial) next)
  | n+1 => .pop .saved (fun v x => (v.1,v.2.1,select v.2.1 (x.getD (false,false))))
      (.push .out (fun v => v.2.2) (drain next n))

private def wordCode (next : Code) : Code := scan 0 64 (.pop .saved (fun v _ => v) (drain next 63))
private def stop : Code := .pop .input (fun v _ => v) .halt

private abbrev program (body : Code) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
          Λ := Unit, main := (), σ := Reg, initialState := initial, m := fun _ => body }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

abbrev machine := program (wordCode stop)

private def loop : Code := .peek .input (fun _ x => (true,true,x.join.isSome))
  (.branch (fun v => v.2.2) (.load (fun _ => initial) (wordCode (.goto fun _ => ())))
    (.load (fun _ => initial) stop))

abbrev stream := program loop

private theorem carry_end (x a : Word) :
    BitVec.carry 64 x (~~~a) true = decide (a.toNat ≤ x.toNat) := by
  rw [BitVec.carry_width,BitVec.toNat_not]
  have small := a.isLt
  simp only [Bool.toNat_true,decide_eq_decide]
  omega

private theorem sub_digit (x a : Word) (i : ℕ) (h : i < 64) :
    (x-a).getLsbD i = (x.getLsbD i ^^ ((!(a.getLsbD i)) ^^ BitVec.carry i x (~~~a) true)) := by
  have sum : x-a = x + ~~~a + BitVec.setWidth 64 (BitVec.ofBool true) := by
    rw [BitVec.sub_eq_add_neg,BitVec.neg_eq_not_add,← BitVec.add_assoc]
    rfl
  rw [sum,BitVec.getLsbD_add_add_bool h]
  simp [h]

private def reg (a : Word) (i : ℕ) : Reg := (BitVec.carry i modulus (~~~a) true,BitVec.carry i half (~~~a) true,false)
private def cells (a : Word) (i : ℕ) := (a.getLsbD i,(modulus-a).getLsbD i)
private def slice {α : Type} (f : ℕ → α) (i n : ℕ) := List.ofFn fun j : Fin n => f (i+j.val)

private theorem slice_cons {α : Type} (f : ℕ → α) (i n : ℕ) :
    slice f i (n+1) = f i :: slice f (i+1) n := by
  simp only [slice,List.ofFn_succ,Fin.val_zero,Nat.add_zero,Fin.val_succ,List.cons.injEq,true_and]
  congr 1; funext j; congr 1; omega

private theorem scan_spec (a : Word) (n i : ℕ) (h : i+n ≤ 64) (tail : Code) (xs saved out) :
    TM2.stepAux (scan i n tail) (reg a i)
      (mem ((slice (fun j => some (a.getLsbD j)) i n) ++ xs) saved out) =
      TM2.stepAux tail (reg a (i+n)) (mem xs ((slice (cells a) i n).reverse ++ saved) out) := by
  induction n generalizing i saved with
  | zero => simp [slice,scan]
  | succ n ih =>
    have lt : i < 64 := by omega
    have negbit : (~~~a).getLsbD i = !a.getLsbD i := by simp [lt]
    have next : reg a (i+1) = (Bool.atLeastTwo (modulus.getLsbD i) (!a.getLsbD i) (reg a i).1,
        Bool.atLeastTwo (half.getLsbD i) (!a.getLsbD i) (reg a i).2.1,false) := by
      simp only [reg,BitVec.carry_succ,negbit]
    simp only [slice_cons,List.cons_append,scan,TM2.stepAux,mem,List.head?_cons,List.tail_cons,Option.join_some,
      Option.getD_some,updIn,updSaved,←next,List.reverse_cons,List.append_assoc,List.nil_append]
    rw [show cells a i = (a.getLsbD i,modulus.getLsbD i ^^ ((!a.getLsbD i) ^^ (reg a i).1)) by
      unfold cells; rw [sub_digit modulus a i lt]; rfl]
    simpa only [show i+1+n = i+(n+1) by omega] using ih (i+1) (by omega) (_ :: saved)

private theorem drain_spec (next : Code) (xs : List (Option Bool)) (bs : List (Bool × Bool)) (pos nonneg tmp : Bool) (out : List Bool) :
    TM2.stepAux (drain next bs.length) (pos,nonneg,tmp) (mem xs bs out) =
      TM2.stepAux next initial (mem xs [] ((!nonneg) :: ((bs.map (select nonneg)).reverse ++ out))) := by
  induction bs generalizing tmp out with
  | nil => simp [drain,TM2.stepAux,updOut,mem]
  | cons p bs ih =>
    simp only [List.length_cons,drain,TM2.stepAux,mem,List.head?_cons,Option.getD_some,List.tail_cons,updSaved,
      updOut,List.map_cons,List.reverse_cons,List.append_assoc,List.singleton_append]
    exact ih _ _

private def word (a : Fin Params.v1Modulus) : Word :=
  BitVec.ofNatLT a.val (a.isLt.trans (by decide))

private theorem chosen (a : Fin Params.v1Modulus) (i : ℕ) :
    select (reg (word a) 64).2.1 (cells (word a) i) = (centre a).natAbs.testBit i := by
  change select (BitVec.carry 64 half (~~~word a) true) _ = _
  rw [carry_end]
  change select (decide (a.val ≤ Params.v1Modulus/2)) _ = _
  by_cases h : a.val ≤ Params.v1Modulus/2
  · simp [select,h,cells,word,centre]
  · have le : word a ≤ modulus := by change a.val ≤ Params.v1Modulus; exact a.isLt.le
    have mag : (centre a).natAbs = Params.v1Modulus - a.val := by
      rw [centre,ite_eq_right h]
      have := a.isLt
      omega
    simp only [h,decide_false,select,Bool.false_eq_true,ite_false,cells,mag]
    change (modulus-word a).toNat.testBit i = _
    rw [BitVec.toNat_sub_of_le le]
    rfl

private theorem sign (a : Fin Params.v1Modulus) : (!(reg (word a) 64).2.1) = decide (centre a < 0) := by
  change (!BitVec.carry 64 half (~~~word a) true) = _
  rw [carry_end]
  change (!decide (a.val ≤ Params.v1Modulus/2)) = _
  have := a.isLt
  unfold centre
  split <;> simp_all

private theorem word_step (a : Fin Params.v1Modulus) (xs : List (Option Bool)) (out : List Bool) (next : Code) :
    TM2.stepAux (scan 0 64 (.pop .saved (fun v _ => v) (drain next 63))) initial
      (mem ((seedBits (wordBytes 8 a.val)).map some ++ xs) [] out) =
      TM2.stepAux next initial (mem xs [] (KeyOracleMagnitude.input (centre a) 63 ++ out)) := by
  let x := word a
  let pairs := slice (cells x) 0 63
  have inp : (seedBits (wordBytes 8 a.val)).map some =
      slice (fun j => some (x.getLsbD j)) 0 64 := by
    rw [FreshStateWitness.encoded_word]
    simp only [slice,List.map_ofFn,Function.comp_def,Nat.zero_add,x,word,BitVec.getLsbD_ofNatLT]
  have bits : slice (cells x) 0 64 = pairs ++ [cells x 63] := by
    change List.ofFn _ = _; rw [List.ofFn_succ_last]; rfl
  have mag : pairs.map (select (reg x 64).2.1) =
      (centre a).natAbs.bits ++ List.replicate (63-(centre a).natAbs.size) false := by
    have fit : (centre a).natAbs < 2^63 := by
      rw [centre_eq_valMinAbs]; exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
    rw [← Nat.size_eq_bits_len,← FreshCounter.padded _ _ fit]
    simp only [pairs,slice,List.map_ofFn,Function.comp_def,Nat.zero_add,x,chosen]
  have len : pairs.reverse.length = 63 := by simp [pairs,slice]
  have start : initial = reg x 0 := by simp [initial,reg]
  rw [inp,start,scan_spec x 64 0 (by decide),bits]
  simp only [TM2.stepAux,List.reverse_append,List.reverse_singleton,List.singleton_append,List.append_nil,
    mem,List.tail_cons,updSaved,Nat.zero_add]
  rw [show drain next 63 = drain next pairs.reverse.length by rw [len],drain_spec]
  simp only [List.map_reverse,List.reverse_reverse,mag,x,sign,KeyOracleMagnitude.input,List.cons_append]
  rfl

private theorem centered_step (a : Fin Params.v1Modulus) :
    machine.tm.step (initList machine.tm (machineInput (seedBits (wordBytes 8 a.val)) [])) =
      some (haltList machine.tm (KeyOracleMagnitude.input (centre a) 63)) := by
  have init : (initList machine.tm (machineInput (seedBits (wordBytes 8 a.val)) [])).stk =
      mem (machineInput (seedBits (wordBytes 8 a.val)) []) [] [] := by funext k; cases k <;> rfl
  have halt (bs) : haltList machine.tm bs = ⟨none,initial,mem [] [] bs⟩ := by
    unfold haltList; congr 1; funext k; cases k <;> rfl
  apply congrArg some
  change TM2.stepAux (wordCode stop) initial (initList machine.tm (machineInput (seedBits (wordBytes 8 a.val)) [])).stk = _
  rw [init]
  erw [halt]
  have h := word_step a [none] [] stop
  simp only [wordCode,machineInput,List.map_nil,List.append_nil,stop,TM2.stepAux,mem,List.tail_cons,updIn] at h ⊢
  exact h

private def raw (a : Fin Params.v1Modulus) := (seedBits (wordBytes 8 a.val)).map some
private def padded (a : Fin Params.v1Modulus) := KeyOracleMagnitude.input (centre a) 63

private def running (xs : List (Option Bool)) (out : List Bool) : stream.tm.Cfg :=
  ⟨some (),initial,mem xs [] out⟩

private theorem stream_word (a : Fin Params.v1Modulus) (xs : List (Option Bool)) (out : List Bool) :
    stream.tm.step (running (raw a ++ xs) out) = some (running xs (padded a ++ out)) := by
  have nonempty : (raw a).head?.join.isSome = true := by
    simp only [raw,FreshStateWitness.encoded_word,List.ofFn_succ]
    rfl
  have test : (raw a ++ xs).head?.join.isSome = true := by
    cases h : raw a with
    | nil => simp [h] at nonempty
    | cons b bs => simpa only [h,List.head?_cons,List.cons_append] using nonempty
  apply congrArg some
  change TM2.stepAux loop initial (mem (raw a ++ xs) [] out) = _
  simp only [loop,TM2.stepAux,mem,test,Bool.cond_true]
  exact word_step a xs out (.goto fun _ => ())

theorem stream_run (words : List (Fin Params.v1Modulus)) :
    Runs stream.tm
      (initList stream.tm (machineInput (words.flatMap fun a => seedBits (wordBytes 8 a.val)) []))
      (haltList stream.tm (words.reverse.flatMap fun a => KeyOracleMagnitude.input (centre a) 63)) (words.length+1) := by
  have go (ws : List (Fin Params.v1Modulus)) (out : List Bool) :
      Runs stream.tm (running (ws.flatMap raw ++ [none]) out)
        (haltList stream.tm (ws.reverse.flatMap padded ++ out)) (ws.length+1) := by
    induction ws generalizing out with
    | nil =>
      apply runs_step
      apply congrArg some
      change TM2.stepAux loop initial (mem [none] [] out) = _
      simp only [loop,stop,TM2.stepAux,mem,List.head?_cons,Option.join_some,Option.isSome_none,Bool.cond_false,
        List.tail_cons,updIn,List.reverse_nil,List.flatMap_nil,List.nil_append]
      unfold haltList; congr 1; funext k; cases k <;> rfl
    | cons a ws ih =>
      simpa only [List.flatMap_cons,List.append_assoc,List.reverse_cons,List.flatMap_append,List.flatMap_nil,List.nil_append,
        List.length_cons,Nat.one_add] using runs_join (runs_step (stream_word a (ws.flatMap raw ++ [none]) out))
          (ih (padded a ++ out))
  have init : initList stream.tm (machineInput (words.flatMap fun a => seedBits (wordBytes 8 a.val)) []) =
      running (words.flatMap raw ++ [none]) [] := by
    unfold initList running; congr 1; funext k; cases k <;> simp [machineInput,List.map_flatMap,mem,stream,program]; rfl
  rw [init]
  change Runs stream.tm _ (haltList stream.tm (words.reverse.flatMap padded)) _
  have h := go words []
  rw [List.append_nil] at h
  exact h

theorem polynomial (v : RqC Params.v1Modulus 64) :
    Runs stream.tm (initList stream.tm (machineInput (seedBits (RqC.encode v)) []))
      (haltList stream.tm ((List.ofFn v.coeff).reverse.flatMap fun a => KeyOracleMagnitude.input (centre a) 63)) 65 := by
  have h := stream_run (List.ofFn v.coeff)
  rw [List.length_ofFn] at h
  have input : seedBits (RqC.encode v) =
      (List.ofFn v.coeff).flatMap (fun a => seedBits (wordBytes 8 a.val)) := by
    simp only [RqC.encode,encodeFn,seedBits,List.ofFn_eq_map,← List.flatMap_def,List.flatMap_assoc,List.flatMap_map]
  rw [input]
  exact h

private theorem word_size (body next : Code) :
    statementSize (program body).tm (wordCode next) = 321 + statementSize (program body).tm next := by
  let size := statementSize (program body).tm
  have scanSize (n i : ℕ) (tail : Code) : size (scan i n tail) = 3*n + size tail := by
    induction n generalizing i with
    | zero => simp [scan]
    | succ n ih => change 1+(1+(1+size (scan (i+1) n tail))) = _; rw [ih]; omega
  have drainSize (n : ℕ) : size (drain next n) = 2*n+2+size next := by
    induction n with
    | zero => change 1+(1+size next) = _; omega
    | succ n ih => change 1+(1+size (drain next n)) = _; rw [ih]; omega
  change size (scan 0 64 _) = _
  rw [scanSize]
  change 3*64+(1+size (drain next 63)) = _
  rw [drainSize]; change 3*64+(1+(2*63+2+size next)) = 321+size next; omega

private theorem program_size (body : Code) : controlSize (program body).tm = 21 + statementSize (program body).tm body := by
  have alph (k : Stack) : Nat.card (Γ k) = match k with | .input => 3 | .saved => 4 | .out => 2 := by
    cases k <;> simp [Γ,Nat.card_eq_fintype_card]
  change Nat.card Reg + Nat.card Unit + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ _ : Unit, statementSize (program body).tm body) = _
  simp only [alph,Nat.card_eq_fintype_card,Finset.sum_const,Fintype.card_unit,Finset.card_univ,one_nsmul]
  congr 1

theorem control : controlSize machine.tm = 344 := by
  rw [machine,program_size,word_size]; rfl

set_option maxRecDepth 2048 in
theorem stream_control : controlSize stream.tm = 349 := by
  rw [stream,program_size]
  change 21+(1+(1+(1+statementSize (program loop).tm (wordCode (.goto fun _ => ())))+(1+2))) = _
  rw [word_size]; rfl

theorem polynomial_resources :
    controlSize stream.tm = 349 ∧ ∀ v : RqC Params.v1Modulus 64,
      Runs stream.tm (initList stream.tm (machineInput (seedBits (RqC.encode v)) []))
        (haltList stream.tm ((List.ofFn v.coeff).reverse.flatMap fun a => KeyOracleMagnitude.input (centre a) 63)) 65 :=
  ⟨stream_control,polynomial⟩

def writer := PhysicalTapeSequence.machine machine (KeyOracleMagnitude.machine true)

theorem coefficient (a : Fin Params.v1Modulus) :
    Nonempty (TM2OutputsInTime writer.tm
      ((machineInput (seedBits (wordBytes 8 a.val)) []).map writer.inputAlphabet.symm)
      (some ((Params.ModuleSISWire.integer (centre a)).map writer.outputAlphabet.symm)) 262) := by
  let raw := machineInput (seedBits (wordBytes 8 a.val)) []
  let signed := KeyOracleMagnitude.input (centre a) 63
  let bits := Params.ModuleSISWire.integer (centre a)
  let mag := KeyOracleMagnitude.machine true
  have first : TM2OutputsInTime machine.tm (raw.map machine.inputAlphabet.symm)
      (some (signed.map machine.outputAlphabet.symm)) 1 := by
    change TM2OutputsInTime machine.tm (raw.map id) (some (signed.map id)) _
    erw [List.map_id,List.map_id]
    exact { steps := 1, evals_in_steps := runs_step (centered_step a), steps_le_m := le_rfl }
  have second : TM2OutputsInTime mag.tm ((machineInput signed []).map mag.inputAlphabet.symm)
      (some (bits.map mag.outputAlphabet.symm)) 129 := by
    change TM2OutputsInTime mag.tm ((machineInput signed []).map id) (some (bits.map id)) _
    erw [List.map_id,List.map_id]
    exact { steps := 129, evals_in_steps := KeyOracleMagnitude.field a, steps_le_m := le_rfl }
  have fit : (centre a).natAbs < 2^63 := by
    rw [centre_eq_valMinAbs]; exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
  have len : signed.length = 64 := by
    simp only [signed,KeyOracleMagnitude.input,List.length_cons,List.length_append,List.length_replicate,
      Nat.size_eq_bits_len,Nat.add_sub_of_le (Nat.size_le.mpr fit)]
  have composed := PhysicalTapeSequence.outputs machine mag first second
  rw [len] at composed
  exact composed

theorem resources :
    controlSize writer.tm = 445 ∧ ∀ a : Fin Params.v1Modulus,
      Nonempty (TM2OutputsInTime writer.tm ((machineInput (seedBits (wordBytes 8 a.val)) []).map writer.inputAlphabet.symm)
        (some ((Params.ModuleSISWire.integer (centre a)).map writer.outputAlphabet.symm)) 262) := by
  refine ⟨?_,coefficient⟩
  rw [writer,PhysicalTapeSequence.control,control,KeyOracleMagnitude.control]
  rfl

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCenter
