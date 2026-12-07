import Mathlib.Data.Nat.Digits.Lemmas
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.StateWitness

/-!
# Canonical iteration counters from recursive field words
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshCounter

open Protocols.IVC Turing PhysicalBitProgram PhysicalTapeUpdate Circuit FreshColumnBatch FreshStateWitness
open PhysicalBitFilter (output Reg Stack Γ mem updateIn updateOut)
attribute [local instance] fact_nonSquare_v1

def code (δ : Bool → Bool → Bool × Option Bool) : TM2.Stmt Γ Unit (Reg Bool) :=
  .pop .input (fun v b => (v.1,b.join)) <|
    .branch (fun v => v.2.isSome)
      (.load (fun v => δ v.1 (v.2.getD false)) <|
        .branch (fun v => v.2.isSome)
          (.push .out (fun v => v.2.getD false) (.goto fun _ => ()))
          (.goto fun _ => ()))
      (.load (fun _ => (false,none)) .halt)

abbrev reverseMachine (δ : Bool → Bool → Bool × Option Bool) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Unit, main := (), σ := Reg Bool, initialState := (false,none), m := fun _ => code δ }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def cfg (δ : Bool → Bool → Bool × Option Bool) (q : Bool) (prev : Option Bool) (xs acc : List Bool) :
    (reverseMachine δ).tm.Cfg := ⟨some (), (q,prev), mem (machineInput xs []) [] acc⟩

theorem run (δ : Bool → Bool → Bool × Option Bool) (q : Bool) (prev : Option Bool) (xs acc : List Bool) :
    (flip bind (reverseMachine δ).tm.step)^[xs.length+1] (some (cfg δ q prev xs acc)) =
      some (haltList (reverseMachine δ).tm ((output δ q xs).reverse ++ acc)) := by
  induction xs generalizing q prev acc with
  | nil =>
    change some (TM2.stepAux (code δ) _ _) = _
    simp only [code,TM2.stepAux,mem,updateIn,machineInput,List.map_nil,List.append_nil,List.head?_cons,
      List.tail_cons,Option.join_some,Option.isSome_none,Bool.cond_false,output,List.reverse_nil,List.nil_append]
    congr 2
    funext k
    cases k <;> rfl
  | cons b xs ih =>
    let v := δ q b
    have step : (reverseMachine δ).tm.step (cfg δ q prev (b::xs) acc) =
        some (cfg δ v.1 v.2 xs (v.2.toList ++ acc)) := by
      change some (TM2.stepAux (code δ) _ _) = _
      cases hv : δ q b with
      | mk q' o => cases o <;> simp [code,TM2.stepAux,cfg,machineInput,mem,updateIn,updateOut,v,hv] <;> rfl
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (reverseMachine δ).tm.step)^[xs.length+1] ((reverseMachine δ).tm.step (cfg δ q prev (b::xs) acc)) = _
    rw [step,ih]
    have rev (o : Option Bool) : o.toList.reverse = o.toList := by cases o <;> rfl
    simp only [output,List.reverse_append,List.append_assoc,rev,v]

noncomputable def reverseCost (δ : Bool → Bool → Bool × Option Bool) : Cost :=
  ⟨controlSize (reverseMachine δ).tm,1,1⟩

theorem reverse_run (δ : Bool → Bool → Bool × Option Bool) :
    At (reverseCost δ) raw raw (fun xs => (output δ false xs).reverse) := by
  refine ⟨⟨reverseMachine δ,?_,le_rfl,?_⟩⟩
  · intro k; cases k <;> dsimp [Γ] <;> infer_instance
  · intro xs
    have init : initList (reverseMachine δ).tm (machineInput xs []) = cfg δ false none xs [] := by
      unfold initList cfg; congr 1; funext k; cases k <;> rfl
    refine ⟨{steps := xs.length+1,evals_in_steps := ?_,steps_le_m := by simp [raw,reverseCost]}⟩
    change (flip bind (reverseMachine δ).tm.step)^[_] (some (initList _ _)) = some (haltList _ _)
    simp only [Equiv.refl_symm,Equiv.coe_refl,List.map_id,raw,id_eq,init]
    simpa only [List.append_nil] using
      run δ false none xs []

def keep (_ b : Bool) : Bool × Option Bool := (false,some b)

def significant (seen b : Bool) : Bool × Option Bool :=
  (seen || b, if seen || b then some b else none)

theorem keep_all (xs : List Bool) : output keep false xs = xs := by
  induction xs <;> simp [output,keep, *]

theorem after_one (xs : List Bool) : output significant true xs = xs := by
  induction xs <;> simp [output,significant, *]

theorem skip_padding (k : ℕ) (xs : List Bool) :
    output significant false (List.replicate k false ++ xs) = output significant false xs := by
  induction k <;> simp [List.replicate_succ,output,significant, *]

theorem canonical_bits (n : ℕ) : CanonicalStageWire.nat.encode n = n.bits := by
  change (Nat.digits 2 n).map _ = _
  rw [Nat.digits_two_eq_bits,List.map_map]
  have ident : (fun d : ℕ => d == 1) ∘ (fun b : Bool => cond b 1 0) = id := by funext b; cases b <;> rfl
  rw [ident,List.map_id]

theorem last_one (n : ℕ) (h : n ≠ 0) : ∃ pre, n.bits = pre ++ [true] := by
  induction n using Nat.binaryRec' with
  | zero => contradiction
  | bit b n hb ih =>
    rw [Nat.bits_append_bit _ _ hb]
    by_cases hn : n = 0
    · subst n; exact ⟨[],by rw [hb rfl]; rfl⟩
    · obtain ⟨pre,eqn⟩ := ih hn
      exact ⟨b::pre,by rw [eqn]; rfl⟩

theorem padded (n w : ℕ) (h : n < 2^w) :
    List.ofFn (fun j : Fin w => n.testBit j.val) = n.bits ++ List.replicate (w-n.bits.length) false := by
  have len := (Nat.digits_length_le_iff (by decide : 1 < 2) n).mpr h
  rw [Nat.digits_two_eq_bits,List.length_map] at len
  apply List.ext_getElem
  · simp; omega
  · intro i left right
    rw [List.getElem_ofFn,Nat.testBit_eq_inth]
    by_cases hi : i < n.bits.length
    · rw [List.getElem_append_left hi,List.getI_eq_getElem _ hi]
    · rw [List.getElem_append_right (by omega),List.getElem_replicate,List.getI_eq_default _ (show n.bits.length ≤ i by omega)]
      rfl

theorem trim_word (n w : ℕ) (h : n < 2^w) :
    (output significant false (List.ofFn fun i : Fin w => n.testBit i.val).reverse).reverse =
      CanonicalStageWire.nat.encode n := by
  rw [padded n w h,List.reverse_append,List.reverse_replicate,skip_padding,canonical_bits]
  by_cases hn : n = 0
  · subst n; rfl
  · obtain ⟨pre,e⟩ := last_one n hn
    simp [e,List.reverse_append,output,significant,after_one]

variable (a : Application) (seed : List UInt8)

def pos : Fin (2^a.logCols) :=
  ⟨21, by have := FreshStateWitness.room a; unfold columnLimit v1LaneFirstColumn at *; omega⟩

def counter (x : Pair) := ((a.relation seed).read x.2).1.iteration

theorem counter_read (x : Pair) :
    counter a seed x = ((a.lane seed).lay.decodeAt x.2 (column a (pos a))).val := by
  let env := circuitEnv ((a.lane seed).lay.decodeLaneC x.2)
  change ((Lin.var 12).eval env).val = _
  rw [Lin.eval_var]
  change (Poseidon2.zAt _ 21).val = _
  apply congrArg Fin.val
  exact dite_eq_left (pos a).isLt

def little (n w : ℕ) := List.ofFn fun i : Fin w => n.testBit i.val

theorem little_succ (n w : ℕ) : little n (w+1) = n.testBit 0 :: little (n/2) w := by
  unfold little
  rw [List.ofFn_succ]
  simp only [Fin.val_zero,Fin.val_succ,Nat.testBit_add_one]

def adjust (up done b : Bool) : Bool × Option Bool :=
  if done then (true,some b) else (b != up,some (!b))

theorem adjusted (up : Bool) (xs : List Bool) : output (adjust up) true xs = xs := by
  induction xs <;> simp [output,adjust, *]

theorem neighbors (n w : ℕ) :
    output (adjust true) false (little n w) = little (n+1) w ∧
    output (adjust false) false (little (n+1) w) = little n w := by
  induction w generalizing n with
  | zero => constructor <;> rfl
  | succ w ih =>
    rw [little_succ,little_succ]
    rcases Nat.mod_two_eq_zero_or_one n with h | h
    · have hn : (n+1)%2 = 1 := by omega
      have eqn : (n+1)/2 = n/2 := by omega
      simp [output,adjust,Nat.testBit_zero,h,hn,eqn,adjusted]
    · have hn : (n+1)%2 = 0 := by omega
      have eqn : (n+1)/2 = n/2+1 := by omega
      simpa [output,adjust,Nat.testBit_zero,h,hn,eqn] using ih (n/2)

def boundedCost (c d width : ℕ) (q : Cost) : Cost :=
  ⟨c+q.control+43,0,d+(q.slope+2)*width+q.fixed+4⟩

theorem bounded_sequence {α β : Type} {input : Encoding α} {middle : Encoding β} {f : α → β}
    {c d width : ℕ} (cost : Cost) (g : List Bool → List Bool)
    (first : Nonempty (AffineMachine c 0 d input middle f))
    (short : ∀ x, (middle.encode (f x)).length ≤ width) (second : At cost raw raw g) :
    At (boundedCost c d width cost) input raw (fun x => g (middle.encode (f x))) := by
  obtain ⟨p⟩ := first
  obtain ⟨q⟩ := second
  refine ⟨⟨PhysicalTapeSequence.machine p.machine q.machine,?_,?_,?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact p.finiteAlphabet k
    · exact q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add p.controlBound q.controlBound) _
  · intro x
    obtain ⟨left⟩ := p.computes x
    obtain ⟨right⟩ := q.computes (middle.encode (f x))
    obtain ⟨run⟩ := PhysicalTapeSequence.outputs p.machine q.machine left right
    refine ⟨{run with steps_le_m := run.steps_le_m.trans ?_}⟩
    have h := Nat.mul_le_mul_left (cost.slope+2) (short x)
    change 0*(input.encode x).length+d+(cost.slope*(middle.encode (f x)).length+cost.fixed)+
      2*(middle.encode (f x)).length+4 ≤ 0*_+(d+(cost.slope+2)*width+cost.fixed+4)
    rw [Nat.add_mul] at h
    omega

noncomputable def columnCost : Cost := ⟨controlSize FreshDigitArithmetic.program.tm+627252,0,4832362774⟩

noncomputable def normalizedCost (c d : ℕ) (δ : Bool → Bool → Bool × Option Bool) :=
  let first := boundedCost c d 64 (reverseCost δ)
  boundedCost first.control first.fixed 64 (reverseCost significant)

theorem normalize {α β : Type} {input : Encoding α} {middle : Encoding β} {f : α → β}
    {c d : ℕ} (δ : Bool → Bool → Bool × Option Bool) (value width : α → ℕ)
    (first : Nonempty (AffineMachine c 0 d input middle f)) (short : ∀ x, (middle.encode (f x)).length ≤ 64)
    (field : ∀ x, value x < 2^(width x))
    (bits : ∀ x, output δ false (middle.encode (f x)) = little (value x) (width x)) :
    At (normalizedCost c d δ) input CanonicalStageWire.nat value := by
  have scan := bounded_sequence (reverseCost δ) _ first short (reverse_run δ)
  have read := bounded_sequence (width:=64) (reverseCost significant) _ scan (fun x => by
    change (output δ false (middle.encode (f x))).reverse.length ≤ 64
    rw [List.length_reverse]
    exact (PhysicalBitFilter.size δ false _).trans (short x)) (reverse_run significant)
  apply At.transport (p:=normalizedCost c d δ) read id (fun _ => rfl)
  intro x
  change (output significant false (output δ false (middle.encode (f x))).reverse).reverse = _
  rw [bits]
  exact trim_word _ _ (field x)

noncomputable def counterCost := normalizedCost columnCost.control columnCost.fixed keep
noncomputable def nextCost := normalizedCost columnCost.control columnCost.fixed (adjust true)
noncomputable def priorCost := normalizedCost counterCost.control counterCost.fixed (adjust false)

theorem column_word (x : Pair) :
    word a seed (column a (pos a)) x = little (counter a seed x) 64 := by rw [counter_read]; rfl

theorem small (x : Pair) : counter a seed x + 1 < 2^64 := by
  rw [counter_read]
  exact Nat.succ_lt_succ (Fin.isLt _) |>.trans_le (by decide : Params.v1Modulus+1 ≤ 2^64)

theorem computes :
    At counterCost BitByteCall.successfulOpening CanonicalStageWire.nat (counter a seed) := by
  apply normalize keep (counter a seed) (fun _ => 64) (BitByteCall.column a (column a (pos a)) seed)
    (fun _ => List.length_ofFn.le) (fun x => Nat.lt_trans (Nat.lt_succ_self _) (small a seed x))
  intro x
  exact (keep_all _).trans (column_word a seed x)

theorem next :
    At nextCost BitByteCall.successfulOpening CanonicalStageWire.nat (fun x => counter a seed x+1) := by
  apply normalize (adjust true) _ (fun _ => 64) (BitByteCall.column a (column a (pos a)) seed)
    (fun _ => List.length_ofFn.le) (small a seed)
  intro x
  change output _ false (word a seed _ x) = _
  rw [column_word]
  exact (neighbors _ _).1

theorem counter_width (x : Pair) : (CanonicalStageWire.nat.encode (counter a seed x)).length ≤ 64 := by
  have h := (Nat.digits_length_le_iff (by decide : 1 < 2) (counter a seed x)).mpr
    ((Nat.lt_succ_self _).trans (small a seed x))
  rwa [canonical_bits,← List.length_map (f:=fun b : Bool => cond b 1 0),← Nat.digits_two_eq_bits]

def zeroTest : Expr := .equal .input (.const [])
noncomputable def baseCost := boundedCost counterCost.control counterCost.fixed 64 zeroTest.cost

theorem base :
    At baseCost BitByteCall.successfulOpening raw (fun x => [decide (counter a seed x = 0)]) := by
  have run := bounded_sequence zeroTest.cost _ (computes a seed) (counter_width a seed) zeroTest.compileAtCost
  apply At.transport (p:=baseCost) run id (fun _ => rfl)
  intro x
  change [decide (CanonicalStageWire.nat.encode (counter a seed x) = [])] = _
  have enc (n : ℕ) : CanonicalStageWire.nat.encode n = [] ↔ n = 0 := by
    change (Nat.digits 2 n).map _ = [] ↔ _
    simp [Nat.digits_eq_nil_iff_eq_zero]
  simp only [enc]; rfl

theorem prior :
    At priorCost BitByteCall.successfulOpening CanonicalStageWire.nat (fun x => counter a seed x-1) := by
  have fits (n : ℕ) : n < 2^n.bits.length := by
    have h := Nat.lt_base_pow_length_digits (m:=n) (by decide : 1 < 2)
    rwa [Nat.digits_two_eq_bits,List.length_map] at h
  apply normalize (adjust false) _ (fun x => (counter a seed x).bits.length) (computes a seed)
  · exact counter_width a seed
  · intro x
    exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) (fits _)
  · intro x
    rw [canonical_bits]
    generalize counter a seed x = n
    cases n with
    | zero => rfl
    | succ n =>
      have eqn : little (n+1) (n+1).bits.length = (n+1).bits := by
        simpa [little] using padded (n+1) _ (fits (n+1))
      exact (congrArg (output (adjust false) false) eqn.symm).trans (neighbors _ _).2

theorem counters (a : Application) (seed : List UInt8) :
    Nonempty (AffineMachine counterCost.control 0 4832363168 BitByteCall.successfulOpening
      CanonicalStageWire.nat (fun x => ((a.relation seed).read x.2).1.iteration)) ∧
    Nonempty (AffineMachine nextCost.control 0 4832363168 BitByteCall.successfulOpening
      CanonicalStageWire.nat (fun x => ((a.relation seed).read x.2).1.iteration + 1)) ∧
    Nonempty (AffineMachine priorCost.control 0 4832363562 BitByteCall.successfulOpening
      CanonicalStageWire.nat (fun x => ((a.relation seed).read x.2).1.iteration - 1)) ∧
    PhysicalBitProgram.At baseCost BitByteCall.successfulOpening PhysicalBitProgram.raw
      (fun x => [decide (((a.relation seed).read x.2).1.iteration = 0)]) :=
  ⟨computes a seed, next a seed, prior a seed, base a seed⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshCounter
